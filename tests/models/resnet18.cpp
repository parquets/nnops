/// @file resnet18.cpp
/// @brief End-to-end ResNet-18 forward pass with nnops operators, checked
///        layer by layer against PyTorch.
///
/// The graph is the torchvision definition, rebuilt op by op:
///
///   conv1 7x7 s2 p3 -> bn1 -> relu -> maxpool 3x3 s2 p1
///   4 stages x 2 BasicBlocks (3x3 s?, 3x3 s1; a 1x1 s2 shortcut when the
///   stage changes channels / resolution) -> global avg pool -> fc 512->1000
///
/// Every checkpoint the exporter recorded ("ref.conv1", "ref.layer2.1", ...)
/// is compared here, so a failure names the layer that drifted rather than
/// just the logits.
///
/// Usage:  model_resnet18 [artifact-dir] [--atol X] [--rtol Y]
/// Exit:   0 all checkpoints pass, 1 a checkpoint failed, 77 no artifact
///         (the test is skipped — export it first, see tests/models/README.md).
///
/// The graph runs NHWC (see net_ops.hpp): the convs read HWIO filters, the
/// maxpool reduces over NHWC, and each checkpoint is reordered back to NCHW
/// before it is compared. The BN fold is mandatory — the runner builds only the
/// fused graph — and the fused path does it.

#include "common/model_check.hpp"
#include "common/model_io.hpp"
#include "common/net_ops.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

using model::Buf;
using model::ModelArtifact;
using model::ModelCheck;
using nnops::TensorView;

/// BatchNorm at @p prefix: scale, shift and the two running statistics.
Buf norm(ModelArtifact& m, const std::string& prefix, const TensorView& x)
{
    return model::batch_norm(x, model::batch_norm_params(m, prefix));
}

/// conv -> BN -> @p act, as one operator call when fusion is on. Every conv in
/// this network is followed by that pair, so this is the whole fusion: the BN
/// folds into the weight and @p act becomes the conv's epilogue.
Buf conv_bn(ModelArtifact& m, const TensorView& x,
            const std::string& conv, const std::string& bn,
            nnops::EpilogueActivateType act,
            int64_t kernel, int64_t stride, int64_t pad,
            const TensorView* residual = nullptr,
            bool residual_pre_act = false)
{
    if (model::fuse_enabled()) {
        return model::conv2d_bn_act(x, m.compute(conv + ".weight"),
                                    model::batch_norm_params(m, bn), act,
                                    kernel, stride, pad, 1, residual,
                                    residual_pre_act);
    }
    Buf y = model::conv2d(x, m.compute(conv + ".weight"), kernel, stride, pad);
    y = norm(m, bn, y.view);
    switch (act) {
    case nnops::EpilogueActivateType::None: return y;
    case nnops::EpilogueActivateType::Relu: return model::relu(y.view);
    default: std::abort();  // not used by this network
    }
}

/// One BasicBlock. @p downsample selects the 1x1-conv shortcut, which is what
/// PyTorch builds when the block changes the channel count or resolution.
Buf basic_block(ModelArtifact& m, const std::string& prefix,
                const TensorView& x, int64_t stride, bool downsample)
{
    Buf y = conv_bn(m, x, prefix + ".conv1", prefix + ".bn1",
                    nnops::EpilogueActivateType::Relu, 3, stride, 1);

    // The shortcut is conv+BN with no activation; it folds the same way.
    Buf skip;
    if (downsample) {
        skip = conv_bn(m, x, prefix + ".downsample.0", prefix + ".downsample.1",
                       nnops::EpilogueActivateType::None, 1, stride, 0);
    }
    const TensorView& res = downsample ? skip.view : x;

    // main = relu(main + shortcut). `add_to` puts the residual in the output
    // buffer the conv accumulates into; `residual_pre_activation` makes the
    // conv add it *before* its epilogue, so the relu rides the conv's epilogue
    // (Winograd included) and its separate pass disappears. NNOPS_MODEL_PREACT=0
    // restores the split form for an A/B.
    static const bool preact = [] {
        const char* s = std::getenv("NNOPS_MODEL_PREACT");
        return !(s != nullptr && std::strcmp(s, "0") == 0);
    }();
    if (model::fuse_enabled()) {
        if (preact) {
            return conv_bn(m, y.view, prefix + ".conv2", prefix + ".bn2",
                           nnops::EpilogueActivateType::Relu, 3, 1, 1, &res,
                           /*residual_pre_act=*/true);
        }
        y = conv_bn(m, y.view, prefix + ".conv2", prefix + ".bn2",
                    nnops::EpilogueActivateType::None, 3, 1, 1, &res);
    } else {
        y = conv_bn(m, y.view, prefix + ".conv2", prefix + ".bn2",
                    nnops::EpilogueActivateType::None, 3, 1, 1);
        y = model::add(y.view, res);
    }
    return model::relu(y.view);
}

/// Run the network and compare every recorded checkpoint. Each row of the
/// profile table is one checkpoint, timed without the comparison itself.
int forward(ModelArtifact& m, ModelCheck& check, const TensorView& input)
{
    // Stem: conv1 -> bn1 -> relu. Fused, that is one call and its output is the
    // checkpoint after the relu, so the three-intermediate comparison collapses
    // to one; unfused, each intermediate is checked on its own.
    Buf act;
    if (model::fuse_enabled()) {
        act = model::layer("conv1_bn1_relu", [&] {
            return conv_bn(m, input, "conv1", "bn1",
                           nnops::EpilogueActivateType::Relu, 7, 2, 3);
        });
        model::compare_checkpoint(check, "relu", act.view, m.at("ref.relu"));
    } else {
        act = model::layer("conv1", [&] {
            return model::conv2d(input, m.compute("conv1.weight"), 7, 2, 3);
        });
        model::compare_checkpoint(check, "conv1", act.view, m.at("ref.conv1"));

        act = model::layer("bn1", [&] { return norm(m, "bn1", act.view); });
        model::compare_checkpoint(check, "bn1", act.view, m.at("ref.bn1"));

        act = model::layer("relu", [&] { return model::relu(act.view); });
        model::compare_checkpoint(check, "relu", act.view, m.at("ref.relu"));
    }

    act = model::layer("maxpool", [&] { return model::max_pool(act.view, 3, 2, 1); });
    model::compare_checkpoint(check, "maxpool", act.view, m.at("ref.maxpool"));

    // layer1 keeps the resolution; the other stages start with stride 2.
    const int64_t stage_stride[4] = {1, 2, 2, 2};
    for (int64_t stage = 1; stage <= 4; ++stage) {
        const std::string layer = "layer" + std::to_string(stage);
        for (int64_t blk = 0; blk < 2; ++blk) {
            const std::string p = layer + "." + std::to_string(blk);
            const int64_t stride = (blk == 0) ? stage_stride[stage - 1] : 1;
            Buf out = model::layer(p.c_str(), [&] {
                return basic_block(m, p, act.view, stride, stride != 1);
            });
            model::compare_checkpoint(check, p, out.view, m.at("ref." + p));
            act = std::move(out);
        }
    }

    Buf pooled = model::layer("avgpool", [&] {
        return model::global_avg_pool(act.view);
    });
    model::compare_checkpoint(check, "avgpool", pooled.view, m.at("ref.avgpool"));

    Buf logits = model::layer("logits", [&] {
        return model::linear(model::flatten_to_2d(pooled.view),
                             m.compute("fc.weight"), m.compute("fc.bias"));
    });
    model::compare_checkpoint(check, "logits", logits.view, m.at("ref.logits"));
    return 0;
}

}  // namespace

int main(int argc, char** argv)
{
    std::string dir = NNOPS_MODEL_DATA_DIR "/resnet18";
    double atol = 1e-3;
    double rtol = 1e-3;
    bool f16 = false;
    bool tol_set = false;

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (std::strcmp(a, "--atol") == 0 && i + 1 < argc) {
            atol = std::atof(argv[++i]);
            tol_set = true;
        } else if (std::strcmp(a, "--rtol") == 0 && i + 1 < argc) {
            rtol = std::atof(argv[++i]);
            tol_set = true;
        } else if (std::strcmp(a, "--f16") == 0) {
            f16 = true;
        } else if (a[0] != '-') {
            dir = a;
        }
    }

    ModelArtifact artifact;
    std::string error;
    if (!artifact.load(dir, error)) {
        std::fprintf(stderr, "model_resnet18: %s\n", error.c_str());
        return 77;
    }

    if (!model::fuse_enabled()) {
        // The runner builds only the fused graph, so the BN has to be folded
        // into the conv — which is what fusion does.
        std::fprintf(stderr,
                     "resnet18: the NHWC graph needs the BN fold "
                     "(unset NNOPS_MODEL_FUSE)\n");
        return 2;
    }
    if (f16) {
        // The artifact stays f32 — its ref.* tensors are the PyTorch
        // checkpoints — and the graph consumes converted mirrors.
        artifact.set_compute_dtype(nnops::DataType::f16);
        if (!tol_set) {
            // f16 rounds every layer's output; the f32 1e-3 would fail on the
            // first checkpoint. Every Winograd layer but the 512-channel stage
            // runs F(4,3) here (the 512-channel U is 18.9 MB and loses the L3
            // fence), and their wider error is what sets this bound: measured
            // max |d| 1.3e-1 and max_rel 2.7e-2 at layer1.1.
            atol = 1.5e-1;
            rtol = 3e-2;
        }
    }
    Buf cl_input;
    TensorView input = artifact.compute("input");
    cl_input = model::to_channel_last(input);
    input = cl_input.view;

    std::printf("resnet18: %zu tensors from %s (conv+bn+relu folded, NHWC%s)\n",
                artifact.count(), dir.c_str(), f16 ? ", f16" : "");
    // The untimed pass is the model-load step: it prepacks the Winograd weights
    // (and first-touches every buffer) and it is the pass that checks every
    // checkpoint, so the number below is the steady state with no comparison in
    // it — which is what torch and ORT report.
    ModelCheck verify(atol, rtol);
    forward(artifact, verify, input);
    ModelCheck timed(atol, rtol, /*verbose=*/false);
    timed.set_enabled(false);
    const double ms = model::time_forward([&] { forward(artifact, timed, input); });
    std::printf("forward: %.1f ms\n", ms);
    model::prof_report("resnet18", ms);
    return verify.report("resnet18") == 0 ? 0 : 1;
}
