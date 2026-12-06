/// @file matmul_f16_kernel.cuh
/// @brief The 16-bit GEMM kernel and its launch machinery, shared by the two
///        translation units that instantiate it: one per element type.
///
/// Only those two include this file. The conv TUs want the tile shapes and the
/// device primitives, which stay in matmul_f16.cuh, and must not pay for the
/// kernel bodies or the 24 instantiations each element type expands to.

#pragma once

#include "gemm_common.cuh"
#include "matmul_f16.cuh"
#include "matmul_f16_host.hpp"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>

namespace nnops::backend::cuda {

/// Phi(x) = 0.5(1+erf(x/√2)) on 1024 nodes over [-6, 6], the exact-GELU
/// epilogue's table (see `gelu_phi_at`). Non-const on purpose: a `const`
/// device array is placed in constant memory, whose divergent-index path
/// serialises one address at a time; this one lives in global memory and is
/// read through `__ldg`, so a warp's scattered indices gather through L1.
/// Generated, not typed: every node is 0.5(1+erf(x/√2)) at x = -6 + 12i/1023.
static __device__ float kGeluPhiLut[1024] = {
    9.86587645e-10f, 1.06042525e-09f, 1.13963594e-09f, 1.22459892e-09f, 1.31571953e-09f, 1.41343048e-09f, 1.51819413e-09f, 1.6305039e-09f,
    1.75088694e-09f, 1.87990573e-09f, 2.01816075e-09f, 2.16629287e-09f, 2.32498587e-09f, 2.49496923e-09f, 2.67702127e-09f, 2.87197194e-09f,
    3.08070641e-09f, 3.30416849e-09f, 3.54336444e-09f, 3.79936688e-09f, 4.07331885e-09f, 4.36643871e-09f, 4.68002426e-09f, 5.01545844e-09f,
    5.37421402e-09f, 5.75785974e-09f, 6.16806595e-09f, 6.60661115e-09f, 7.07538866e-09f, 7.57641366e-09f, 8.11183082e-09f, 8.68392214e-09f,
    9.29511568e-09f, 9.9479941e-09f, 1.06453045e-08f, 1.13899684e-08f, 1.21850919e-08f, 1.30339774e-08f, 1.39401355e-08f, 1.49072971e-08f,
    1.59394268e-08f, 1.70407375e-08f, 1.82157044e-08f, 1.94690813e-08f, 2.08059167e-08f, 2.22315717e-08f, 2.37517383e-08f, 2.53724591e-08f,
    2.71001476e-08f, 2.89416102e-08f, 3.09040695e-08f, 3.29951878e-08f, 3.52230936e-08f, 3.7596408e-08f, 4.01242735e-08f, 4.28163842e-08f,
    4.56830172e-08f, 4.87350663e-08f, 5.19840773e-08f, 5.54422852e-08f, 5.91226532e-08f, 6.30389143e-08f, 6.72056147e-08f, 7.16381598e-08f,
    7.63528622e-08f, 8.13669929e-08f, 8.66988348e-08f, 9.23677389e-08f, 9.8394184e-08f, 1.04799839e-07f, 1.11607629e-07f, 1.18841803e-07f,
    1.26528008e-07f, 1.34693368e-07f, 1.43366558e-07f, 1.52577895e-07f, 1.62359423e-07f, 1.72745009e-07f, 1.83770438e-07f, 1.95473521e-07f,
    2.07894198e-07f, 2.21074657e-07f, 2.35059449e-07f, 2.49895618e-07f, 2.65632828e-07f, 2.82323505e-07f, 3.00022982e-07f, 3.18789648e-07f,
    3.38685112e-07f, 3.59774369e-07f, 3.82125974e-07f, 4.05812228e-07f, 4.30909372e-07f, 4.57497789e-07f, 4.85662213e-07f, 5.15491957e-07f,
    5.47081142e-07f, 5.80528942e-07f, 6.15939839e-07f, 6.53423893e-07f, 6.93097018e-07f, 7.3508128e-07f, 7.79505199e-07f, 8.26504074e-07f,
    8.76220316e-07f, 9.28803801e-07f, 9.84412239e-07f, 1.04321155e-06f, 1.10537628e-06f, 1.17109001e-06f, 1.24054579e-06f, 1.31394661e-06f,
    1.39150588e-06f, 1.47344791e-06f, 1.56000846e-06f, 1.65143525e-06f, 1.74798858e-06f, 1.84994186e-06f, 1.9575823e-06f, 2.0712115e-06f,
    2.19114614e-06f, 2.31771872e-06f, 2.45127823e-06f, 2.59219097e-06f, 2.74084133e-06f, 2.8976326e-06f, 3.06298788e-06f, 3.23735093e-06f,
    3.42118718e-06f, 3.61498462e-06f, 3.8192549e-06f, 4.03453435e-06f, 4.26138509e-06f, 4.5003962e-06f, 4.75218487e-06f, 5.01739772e-06f,
    5.29671201e-06f, 5.59083705e-06f, 5.90051558e-06f, 6.2265252e-06f, 6.56967993e-06f, 6.93083176e-06f, 7.31087224e-06f, 7.71073428e-06f,
    8.13139379e-06f, 8.57387161e-06f, 9.03923533e-06f, 9.52860135e-06f, 1.00431368e-05f, 1.05840618e-05f, 1.11526517e-05f, 1.17502389e-05f,
    1.2378216e-05f, 1.30380376e-05f, 1.37312232e-05f, 1.44593596e-05f, 1.52241037e-05f, 1.60271857e-05f, 1.68704114e-05f, 1.77556656e-05f,
    1.86849153e-05f, 1.96602128e-05f, 2.06836991e-05f, 2.17576073e-05f, 2.28842666e-05f, 2.40661053e-05f, 2.53056555e-05f, 2.66055563e-05f,
    2.79685587e-05f, 2.9397529e-05f, 3.0895454e-05f, 3.24654451e-05f, 3.41107428e-05f, 3.58347223e-05f, 3.76408977e-05f, 3.95329276e-05f,
    4.15146203e-05f, 4.35899393e-05f, 4.5763009e-05f, 4.80381206e-05f, 5.04197379e-05f, 5.29125039e-05f, 5.55212468e-05f, 5.82509868e-05f,
    6.1106943e-05f, 6.40945402e-05f, 6.72194162e-05f, 7.04874291e-05f, 7.39046652e-05f, 7.74774467e-05f, 8.12123398e-05f, 8.51161628e-05f,
    8.91959952e-05f, 9.34591859e-05f, 9.79133626e-05f, 0.000102566441f, 0.000107426634f, 0.000112502463f, 0.000117802764f, 0.000123336705f,
    0.000129113788f, 0.000135143867f, 0.000141437156f, 0.000148004239f, 0.000154856085f, 0.000162004059f, 0.000169459933f, 0.0001772359f,
    0.000185344586f, 0.000193799064f, 0.000202612868f, 0.000211800004f, 0.00022137497f, 0.000231352764f, 0.000241748903f, 0.000252579436f,
    0.000263860962f, 0.000275610645f, 0.000287846227f, 0.00030058605f, 0.000313849068f, 0.00032765487f, 0.000342023689f, 0.000356976431f,
    0.000372534682f, 0.000388720736f, 0.00040555761f, 0.000423069061f, 0.000441279611f, 0.000460214565f, 0.00047990003f, 0.000500362937f,
    0.000521631064f, 0.000543733054f, 0.000566698442f, 0.000590557672f, 0.000615342123f, 0.00064108413f, 0.000667817012f, 0.00069557509f,
    0.000724393714f, 0.000754309287f, 0.000785359291f, 0.000817582311f, 0.00085101806f, 0.000885707407f, 0.0009216924f, 0.000959016296f,
    0.000997723586f, 0.00103786002f, 0.00107947264f, 0.00112260981f, 0.00116732122f, 0.00121365794f, 0.00126167247f, 0.00131141869f,
    0.00136295197f, 0.00141632918f, 0.00147160867f, 0.00152885036f, 0.00158811576f, 0.00164946796f, 0.0017129717f, 0.0017786934f,
    0.00184670115f, 0.0019170648f, 0.00198985594f, 0.00206514795f, 0.00214301605f, 0.00222353729f, 0.00230679061f, 0.00239285688f,
    0.00248181889f, 0.00257376141f, 0.00266877124f, 0.00276693719f, 0.00286835016f, 0.00297310312f, 0.00308129119f, 0.00319301164f,
    0.00330836394f, 0.00342744976f, 0.00355037303f, 0.00367723994f, 0.00380815901f, 0.00394324108f, 0.00408259933f, 0.00422634937f,
    0.00437460919f, 0.00452749923f, 0.00468514242f, 0.00484766414f, 0.00501519233f, 0.00518785745f, 0.00536579252f, 0.00554913317f,
    0.00573801763f, 0.00593258674f, 0.00613298402f, 0.00633935565f, 0.0065518505f, 0.00677062015f, 0.0069958189f, 0.00722760378f,
    0.0074661346f, 0.00771157391f, 0.00796408706f, 0.00822384217f, 0.00849101019f, 0.00876576485f, 0.00904828271f, 0.00933874315f,
    0.00963732837f, 0.00994422343f, 0.0102596162f, 0.0105836973f, 0.0109166604f, 0.0112587017f, 0.0116100205f, 0.0119708187f,
    0.0123413012f, 0.0127216755f, 0.0131121521f, 0.013512944f, 0.0139242672f, 0.0143463402f, 0.0147793846f, 0.0152236243f,
    0.015679286f, 0.0161465992f, 0.0166257958f, 0.0171171104f, 0.0176207801f, 0.0181370446f, 0.0186661461f, 0.019208329f,
    0.0197638404f, 0.0203329297f, 0.0209158485f, 0.0215128506f, 0.0221241924f, 0.0227501319f, 0.0233909298f, 0.0240468482f,
    0.0247181518f, 0.0254051069f, 0.0261079815f, 0.0268270458f, 0.0275625714f, 0.0283148316f, 0.0290841013f, 0.0298706569f,
    0.0306747762f, 0.0314967382f, 0.0323368233f, 0.0331953129f, 0.0340724895f, 0.0349686366f, 0.0358840385f, 0.0368189802f,
    0.0377737474f, 0.0387486265f, 0.039743904f, 0.040759867f, 0.0417968028f, 0.0428549986f, 0.0439347419f, 0.0450363196f,
    0.0461600189f, 0.0473061261f, 0.0484749273f, 0.0496667079f, 0.0508817525f, 0.0521203447f, 0.0533827671f, 0.0546693013f,
    0.0559802274f, 0.057315824f, 0.0586763682f, 0.0600621353f, 0.0614733987f, 0.0629104298f, 0.0643734977f, 0.0658628692f,
    0.0673788087f, 0.0689215776f, 0.070491435f, 0.0720886365f, 0.073713435f, 0.0753660798f, 0.0770468169f, 0.0787558886f,
    0.0804935335f, 0.0822599863f, 0.0840554774f, 0.0858802331f, 0.0877344753f, 0.0896184211f, 0.0915322831f, 0.0934762688f,
    0.0954505807f, 0.0974554159f, 0.0994909664f, 0.101557418f, 0.103654952f, 0.105783742f, 0.107943957f, 0.110135759f,
    0.112359305f, 0.114614743f, 0.116902216f, 0.11922186f, 0.121573804f, 0.12395817f, 0.126375071f, 0.128824615f,
    0.131306901f, 0.13382202f, 0.136370057f, 0.138951087f, 0.141565177f, 0.144212386f, 0.146892766f, 0.149606358f,
    0.152353197f, 0.155133307f, 0.157946703f, 0.160793393f, 0.163673374f, 0.166586634f, 0.169533154f, 0.172512902f,
    0.175525839f, 0.178571915f, 0.18165107f, 0.184763237f, 0.187908336f, 0.191086277f, 0.194296964f, 0.197540285f,
    0.200816123f, 0.204124348f, 0.207464821f, 0.210837392f, 0.214241901f, 0.217678177f, 0.22114604f, 0.224645298f,
    0.22817575f, 0.231737185f, 0.235329378f, 0.238952099f, 0.242605103f, 0.246288137f, 0.250000936f, 0.253743227f,
    0.257514725f, 0.261315134f, 0.26514415f, 0.269001456f, 0.272886728f, 0.276799629f, 0.280739814f, 0.284706928f,
    0.288700604f, 0.292720467f, 0.296766133f, 0.300837207f, 0.304933285f, 0.309053953f, 0.313198788f, 0.317367359f,
    0.321559225f, 0.325773936f, 0.330011034f, 0.334270051f, 0.338550511f, 0.342851932f, 0.347173819f, 0.351515675f,
    0.35587699f, 0.36025725f, 0.36465593f, 0.369072502f, 0.373506427f, 0.377957161f, 0.382424154f, 0.386906847f,
    0.391404678f, 0.395917076f, 0.400443466f, 0.404983266f, 0.409535889f, 0.414100744f, 0.418677234f, 0.423264757f,
    0.427862708f, 0.432470475f, 0.437087444f, 0.441712997f, 0.446346513f, 0.450987367f, 0.45563493f, 0.460288573f,
    0.464947661f, 0.46961156f, 0.474279632f, 0.478951239f, 0.483625738f, 0.48830249f, 0.49298085f, 0.497660176f,
    0.502339824f, 0.50701915f, 0.51169751f, 0.516374262f, 0.521048761f, 0.525720368f, 0.53038844f, 0.535052339f,
    0.539711427f, 0.54436507f, 0.549012633f, 0.553653487f, 0.558287003f, 0.562912556f, 0.567529525f, 0.572137292f,
    0.576735243f, 0.581322766f, 0.585899256f, 0.590464111f, 0.595016734f, 0.599556534f, 0.604082924f, 0.608595322f,
    0.613093153f, 0.617575846f, 0.622042839f, 0.626493573f, 0.630927498f, 0.63534407f, 0.63974275f, 0.64412301f,
    0.648484325f, 0.652826181f, 0.657148068f, 0.661449489f, 0.665729949f, 0.669988966f, 0.674226064f, 0.678440775f,
    0.682632641f, 0.686801212f, 0.690946047f, 0.695066715f, 0.699162793f, 0.703233867f, 0.707279533f, 0.711299396f,
    0.715293072f, 0.719260186f, 0.723200371f, 0.727113272f, 0.730998544f, 0.73485585f, 0.738684866f, 0.742485275f,
    0.746256773f, 0.749999064f, 0.753711863f, 0.757394897f, 0.761047901f, 0.764670622f, 0.768262815f, 0.77182425f,
    0.775354702f, 0.77885396f, 0.782321823f, 0.785758099f, 0.789162608f, 0.792535179f, 0.795875652f, 0.799183877f,
    0.802459715f, 0.805703036f, 0.808913723f, 0.812091664f, 0.815236763f, 0.81834893f, 0.821428085f, 0.824474161f,
    0.827487098f, 0.830466846f, 0.833413366f, 0.836326626f, 0.839206607f, 0.842053297f, 0.844866693f, 0.847646803f,
    0.850393642f, 0.853107234f, 0.855787614f, 0.858434823f, 0.861048913f, 0.863629943f, 0.86617798f, 0.868693099f,
    0.871175385f, 0.873624929f, 0.87604183f, 0.878426196f, 0.88077814f, 0.883097784f, 0.885385257f, 0.887640695f,
    0.889864241f, 0.892056043f, 0.894216258f, 0.896345048f, 0.898442582f, 0.900509034f, 0.902544584f, 0.904549419f,
    0.906523731f, 0.908467717f, 0.910381579f, 0.912265525f, 0.914119767f, 0.915944523f, 0.917740014f, 0.919506466f,
    0.921244111f, 0.922953183f, 0.92463392f, 0.926286565f, 0.927911363f, 0.929508565f, 0.931078422f, 0.932621191f,
    0.934137131f, 0.935626502f, 0.93708957f, 0.938526601f, 0.939937865f, 0.941323632f, 0.942684176f, 0.944019773f,
    0.945330699f, 0.946617233f, 0.947879655f, 0.949118248f, 0.950333292f, 0.951525073f, 0.952693874f, 0.953839981f,
    0.95496368f, 0.956065258f, 0.957145001f, 0.958203197f, 0.959240133f, 0.960256096f, 0.961251374f, 0.962226253f,
    0.96318102f, 0.964115962f, 0.965031363f, 0.96592751f, 0.966804687f, 0.967663177f, 0.968503262f, 0.969325224f,
    0.970129343f, 0.970915899f, 0.971685168f, 0.972437429f, 0.973172954f, 0.973892018f, 0.974594893f, 0.975281848f,
    0.975953152f, 0.97660907f, 0.977249868f, 0.977875808f, 0.978487149f, 0.979084152f, 0.97966707f, 0.98023616f,
    0.980791671f, 0.981333854f, 0.981862955f, 0.98237922f, 0.98288289f, 0.983374204f, 0.983853401f, 0.984320714f,
    0.984776376f, 0.985220615f, 0.98565366f, 0.986075733f, 0.986487056f, 0.986887848f, 0.987278324f, 0.987658699f,
    0.988029181f, 0.988389979f, 0.988741298f, 0.98908334f, 0.989416303f, 0.989740384f, 0.990055777f, 0.990362672f,
    0.990661257f, 0.990951717f, 0.991234235f, 0.99150899f, 0.991776158f, 0.992035913f, 0.992288426f, 0.992533865f,
    0.992772396f, 0.993004181f, 0.99322938f, 0.993448149f, 0.993660644f, 0.993867016f, 0.994067413f, 0.994261982f,
    0.994450867f, 0.994634207f, 0.994812143f, 0.994984808f, 0.995152336f, 0.995314858f, 0.995472501f, 0.995625391f,
    0.995773651f, 0.995917401f, 0.996056759f, 0.996191841f, 0.99632276f, 0.996449627f, 0.99657255f, 0.996691636f,
    0.996806988f, 0.996918709f, 0.997026897f, 0.99713165f, 0.997233063f, 0.997331229f, 0.997426239f, 0.997518181f,
    0.997607143f, 0.997693209f, 0.997776463f, 0.997856984f, 0.997934852f, 0.998010144f, 0.998082935f, 0.998153299f,
    0.998221307f, 0.998287028f, 0.998350532f, 0.998411884f, 0.99847115f, 0.998528391f, 0.998583671f, 0.998637048f,
    0.998688581f, 0.998738328f, 0.998786342f, 0.998832679f, 0.99887739f, 0.998920527f, 0.99896214f, 0.999002276f,
    0.999040984f, 0.999078308f, 0.999114293f, 0.999148982f, 0.999182418f, 0.999214641f, 0.999245691f, 0.999275606f,
    0.999304425f, 0.999332183f, 0.999358916f, 0.999384658f, 0.999409442f, 0.999433302f, 0.999456267f, 0.999478369f,
    0.999499637f, 0.9995201f, 0.999539785f, 0.99955872f, 0.999576931f, 0.999594442f, 0.999611279f, 0.999627465f,
    0.999643024f, 0.999657976f, 0.999672345f, 0.999686151f, 0.999699414f, 0.999712154f, 0.999724389f, 0.999736139f,
    0.999747421f, 0.999758251f, 0.999768647f, 0.999778625f, 0.9997882f, 0.999797387f, 0.999806201f, 0.999814655f,
    0.999822764f, 0.99983054f, 0.999837996f, 0.999845144f, 0.999851996f, 0.999858563f, 0.999864856f, 0.999870886f,
    0.999876663f, 0.999882197f, 0.999887498f, 0.999892573f, 0.999897434f, 0.999902087f, 0.999906541f, 0.999910804f,
    0.999914884f, 0.999918788f, 0.999922523f, 0.999926095f, 0.999929513f, 0.999932781f, 0.999935905f, 0.999938893f,
    0.999941749f, 0.999944479f, 0.999947087f, 0.99994958f, 0.999951962f, 0.999954237f, 0.99995641f, 0.999958485f,
    0.999960467f, 0.999962359f, 0.999964165f, 0.999965889f, 0.999967535f, 0.999969105f, 0.999970602f, 0.999972031f,
    0.999973394f, 0.999974694f, 0.999975934f, 0.999977116f, 0.999978242f, 0.999979316f, 0.99998034f, 0.999981315f,
    0.999982244f, 0.99998313f, 0.999983973f, 0.999984776f, 0.999985541f, 0.999986269f, 0.999986962f, 0.999987622f,
    0.99998825f, 0.999988847f, 0.999989416f, 0.999989957f, 0.999990471f, 0.999990961f, 0.999991426f, 0.999991869f,
    0.999992289f, 0.999992689f, 0.999993069f, 0.99999343f, 0.999993773f, 0.999994099f, 0.999994409f, 0.999994703f,
    0.999994983f, 0.999995248f, 0.9999955f, 0.999995739f, 0.999995965f, 0.999996181f, 0.999996385f, 0.999996579f,
    0.999996763f, 0.999996937f, 0.999997102f, 0.999997259f, 0.999997408f, 0.999997549f, 0.999997682f, 0.999997809f,
    0.999997929f, 0.999998042f, 0.99999815f, 0.999998252f, 0.999998349f, 0.99999844f, 0.999998527f, 0.999998608f,
    0.999998686f, 0.999998759f, 0.999998829f, 0.999998895f, 0.999998957f, 0.999999016f, 0.999999071f, 0.999999124f,
    0.999999173f, 0.99999922f, 0.999999265f, 0.999999307f, 0.999999347f, 0.999999384f, 0.999999419f, 0.999999453f,
    0.999999485f, 0.999999514f, 0.999999543f, 0.999999569f, 0.999999594f, 0.999999618f, 0.99999964f, 0.999999661f,
    0.999999681f, 0.9999997f, 0.999999718f, 0.999999734f, 0.99999975f, 0.999999765f, 0.999999779f, 0.999999792f,
    0.999999805f, 0.999999816f, 0.999999827f, 0.999999838f, 0.999999847f, 0.999999857f, 0.999999865f, 0.999999873f,
    0.999999881f, 0.999999888f, 0.999999895f, 0.999999902f, 0.999999908f, 0.999999913f, 0.999999919f, 0.999999924f,
    0.999999928f, 0.999999933f, 0.999999937f, 0.999999941f, 0.999999945f, 0.999999948f, 0.999999951f, 0.999999954f,
    0.999999957f, 0.99999996f, 0.999999962f, 0.999999965f, 0.999999967f, 0.999999969f, 0.999999971f, 0.999999973f,
    0.999999975f, 0.999999976f, 0.999999978f, 0.999999979f, 0.999999981f, 0.999999982f, 0.999999983f, 0.999999984f,
    0.999999985f, 0.999999986f, 0.999999987f, 0.999999988f, 0.999999989f, 0.999999989f, 0.99999999f, 0.999999991f,
    0.999999991f, 0.999999992f, 0.999999992f, 0.999999993f, 0.999999993f, 0.999999994f, 0.999999994f, 0.999999995f,
    0.999999995f, 0.999999995f, 0.999999996f, 0.999999996f, 0.999999996f, 0.999999996f, 0.999999997f, 0.999999997f,
    0.999999997f, 0.999999997f, 0.999999998f, 0.999999998f, 0.999999998f, 0.999999998f, 0.999999998f, 0.999999998f,
    0.999999998f, 0.999999998f, 0.999999999f, 0.999999999f, 0.999999999f, 0.999999999f, 0.999999999f, 0.999999999f,
};

/// The output half of the mainloop, shared with the block-quantized kernel that
/// fills the same panel layouts by decoding instead of copying: either the
/// split's f32 plane, or the staged epilogue behind one barrier.
template <class S, class Elem>
__device__ __forceinline__ void f16_gemm_writeback(const F16Params& p, Elem* const smem,
                                                   int m_tile, int n_tile, int warp_m,
                                                   int warp_n, int lane, Elem* const C,
                                                   const GemmEpilogue& epi,
                                                   const float (&acc)[S::MA][S::NA][4])
{
    const int M = int(p.m), N = int(p.n);
    const int m0 = m_tile + warp_m * S::WM;
    const int n0 = n_tile + warp_n * S::WN;

    // A split's block stops at its accumulator: the sum and the alpha belong to
    // the reduce pass, which sees every plane.
    if (p.partial != nullptr) {
        const int bsz = int(p.batch > 0 ? p.batch : 1);
        const int splits = int(gridDim.z) / bsz;
        const int batch = int(blockIdx.z) / splits;
        const int split = int(blockIdx.z) - batch * splits;
        float* part = p.partial + (int64_t(batch) * splits + split) * M * N;
#pragma unroll
        for (int i = 0; i < S::MA; ++i) {
            const int gm = m0 + i * 16 + lane / 4;
#pragma unroll
            for (int j = 0; j < S::NA; ++j) {
                const int gn = n0 + j * 8 + 2 * (lane % 4);
                if (gm < M && gn + 1 < N) {
                    part[int64_t(gm) * N + gn] = acc[i][j][0];
                    part[int64_t(gm) * N + gn + 1] = acc[i][j][1];
                    if (gm + 8 < M) {
                        part[int64_t(gm + 8) * N + gn] = acc[i][j][2];
                        part[int64_t(gm + 8) * N + gn + 1] = acc[i][j][3];
                    }
                } else {
                    const int rows[2] = {gm, gm + 8};
                    for (int rr = 0; rr < 2; ++rr) {
                        for (int cc = 0; cc < 2; ++cc) {
                            if (rows[rr] < M && gn + cc < N) {
                                part[int64_t(rows[rr]) * N + gn + cc] = acc[i][j][rr * 2 + cc];
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    // The staging buffer is the panel buffer, and the loop no longer ends on a
    // barrier: this one retires every warp's last ldmatrix before the epilogue
    // writes over it.
    __syncthreads();

    // C: lane l holds (m = l/4, n = 2*(l%4)), plus the +1 column and +8 row.
    const int cm = lane / 4;
    const int cn = 2 * (lane % 4);
    if constexpr (!S::StagedEpi) {
        // Straight out: one 4 B store per atom row, masked at the tile edge.
        // Cheaper than staging (no barrier, no round trip) but the stores are
        // scattered, which is why this is the search's other arm, not the
        // default. A row pitch that is not a whole number of 4 B stores -- an
        // odd N on a dense destination -- walks the same two elements as 2 B
        // writes instead, which is what an unpadded N=4103 does.
        const bool pair4 = (p.ldc % 2) == 0;
#pragma unroll
        for (int i = 0; i < S::MA; ++i) {
            const int gm = m0 + i * 16 + cm;
#pragma unroll
            for (int j = 0; j < S::NA; ++j) {
                const int gn = n0 + j * 8 + cn;
                for (int rr = 0; rr < 2; ++rr) {
                    const int row = gm + rr * 8;
                    if (row >= M) {
                        continue;
                    }
                    Elem* const dst = C + int64_t(row) * p.ldc;
                    const float v0 = gemm_epilogue_element<Elem>(epi, acc[i][j][rr * 2], row, gn, dst);
                    const float v1 =
                        gn + 1 < N ?
                            gemm_epilogue_element<Elem>(epi, acc[i][j][rr * 2 + 1], row, gn + 1, dst) :
                            0.0f;
                    if (pair4 && gn + 2 <= N) {
                        *reinterpret_cast<uint32_t*>(dst + gn) = gemm_pack2<Elem>(v0, v1);
                    } else {
                        for (int cc = 0; cc < 2 && gn + cc < N; ++cc) {
                            dst[gn + cc] = gemm_from_float<Elem>(cc == 0 ? v0 : v1);
                        }
                    }
                }
            }
        }
        return;
    }

    // Every slot of the tile is written -- the tail is masked on the way out, not
    // on the way in -- so the staging pass needs no bounds test.
    Elem* const stage = smem;
#pragma unroll
    for (int i = 0; i < S::MA; ++i) {
        const int em = warp_m * S::WM + i * 16 + cm;
        const int gm = m0 + i * 16 + cm;
#pragma unroll
        for (int j = 0; j < S::NA; ++j) {
            const int en = warp_n * S::WN + j * 8 + cn;
            const int gn = n0 + j * 8 + cn;
            // Every slot is written and the tail is masked on the way out, so an
            // out-of-range slot stores zero: the epilogue's own loads (bias, the
            // beta term, the residual) must not run past the tensors.
            const bool in_hi = gm < M && gn < N;
            const bool in_lo = gm + 8 < M && gn < N;
            const Elem* const dhi = C + int64_t(gm) * p.ldc;
            const Elem* const dlo = C + int64_t(gm + 8) * p.ldc;
            const float v0 = in_hi ? gemm_epilogue_element<Elem>(epi, acc[i][j][0], gm, gn, dhi) : 0.0f;
            const float v1 = in_hi && gn + 1 < N ?
                                 gemm_epilogue_element<Elem>(epi, acc[i][j][1], gm, gn + 1, dhi) :
                                 0.0f;
            const float v2 =
                in_lo ? gemm_epilogue_element<Elem>(epi, acc[i][j][2], gm + 8, gn, dlo) : 0.0f;
            const float v3 = in_lo && gn + 1 < N ?
                                 gemm_epilogue_element<Elem>(epi, acc[i][j][3], gm + 8, gn + 1, dlo) :
                                 0.0f;
            *reinterpret_cast<uint32_t*>(&stage[f16_epi_offset<S>(em, en)]) =
                gemm_pack2<Elem>(v0, v1);
            *reinterpret_cast<uint32_t*>(&stage[f16_epi_offset<S>(em + 8, en)]) =
                gemm_pack2<Elem>(v2, v3);
        }
    }
    __syncthreads();

    // 16 B per thread per pass: eight consecutive columns of one row. The chunk
    // the swizzle moved them to is the chunk this thread reads, so the store
    // stays inside one 256 B span of the row and the banks stay clean.
    // The destination's row pitch picks the store width: 16 B for a whole
    // eight halves, 8 B and 4 B for a pitch that only meets those bounds. An
    // unpadded token count -- 1370 on the attention products -- is 4 B aligned,
    // and eight 2 B stores per thread there cost the 16440x1370x64 product
    // roughly a third of its time.
    const int cw = (p.ldc % 8) == 0 ? 16 : (p.ldc % 4) == 0 ? 8
                   : (p.ldc % 2) == 0 ? 4
                                      : 0;
    if (cw == 0) {
        // An odd pitch: one half at a time, with consecutive threads taking
        // consecutive halves of a row, so a warp's 2 B stores still fill one
        // line. Eight stores at a 16 B stride -- the chunk-per-thread shape --
        // do not.
        const int n = S::BM * S::BN;
        for (int i = int(threadIdx.x); i < n; i += S::threads) {
            const int row = i / S::BN;
            const int c = i - row * S::BN;
            const int gm = m_tile + row;
            const int gn = n_tile + c;
            if (gm < M && gn < N) {
                C[int64_t(gm) * p.ldc + gn] = stage[f16_epi_offset<S>(row, c)];
            }
        }
        return;
    }
    const int total = S::BM * S::kNChunks;
    for (int idx = int(threadIdx.x); idx < total; idx += S::threads) {
        const int row = idx / S::kNChunks;
        const int c = idx - row * S::kNChunks;
        const int gm = m_tile + row;
        if (gm >= M) {
            continue;
        }
        const int gn = n_tile + c * 8;
        const Elem* src = &stage[f16_epi_offset<S>(row, c * 8)];
        Elem* dst = C + int64_t(gm) * p.ldc + gn;
        if (gn + 8 <= N) {
            if (cw == 16) {
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
            } else if (cw == 8) {
#pragma unroll
                for (int t = 0; t < 8; t += 4) {
                    *reinterpret_cast<uint2*>(dst + t) =
                        *reinterpret_cast<const uint2*>(src + t);
                }
            } else {
#pragma unroll
                for (int t = 0; t < 8; t += 2) {
                    *reinterpret_cast<uint32_t*>(dst + t) =
                        *reinterpret_cast<const uint32_t*>(src + t);
                }
            }
        } else {
            for (int t = 0; t < 8 && gn + t < N; ++t) {
                dst[t] = src[t];
            }
        }
    }
}

/// The 16-bit GEMM: per-warp value tile from `S`, cp.async ring, swizzled panels.
template <class S, class Elem, bool TransA, bool TransB>
__global__ __launch_bounds__(S::threads, S::MinBlocks) void f16_gemm_kernel(F16Params p)
{
    constexpr int BM = S::BM, BN = S::BN, BK = S::BK, ST = S::stages;
    constexpr int MA = S::MA, NA = S::NA;
    constexpr int LDA = S::LDA;

    // One buffer for both phases: the panels until the k loop ends, the staging
    // buffer after it. The loop's closing barrier is what makes the hand-off
    // legal without a second block of shared memory. Dynamic rather than static,
    // so one launch path covers every tile: the host does the opt-in once and
    // passes the size it computed from the very same constant the kernel
    // indexes with.
    extern __shared__ __align__(16) unsigned char f16_smem_raw[];
    Elem* const smem = reinterpret_cast<Elem*>(f16_smem_raw);
    Elem* const sAbase = smem;
    Elem* const sBbase = smem + ST * BM * LDA;

    const int tid = int(threadIdx.x);
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int warp_m = warp / S::wn;
    const int warp_n = warp - warp_m * S::wn;
    // L2 rasterization: the CTAs of one strip walk n before m, so the strip's
    // B panels are the ones still in the cache (the f32 engine's scheme).
    int blk_m = int(blockIdx.x), blk_n = int(blockIdx.y);
    if constexpr (S::Raster > 0) {
        const int bm = int(gridDim.x), bn = int(gridDim.y);
        const int gsize = S::Raster * bn;
        const int full = bm / S::Raster;
        const int bid = blk_n * bm + blk_m;
        if (bid < full * gsize) {
            const int gid = bid / gsize;
            const int idx = bid - gid * gsize;
            blk_m = gid * S::Raster + idx % S::Raster;
            blk_n = idx / S::Raster;
        } else {
            const int rem = bm - full * S::Raster;
            const int idx = bid - full * gsize;
            blk_m = full * S::Raster + idx % rem;
            blk_n = idx / rem;
        }
    }
    const int m_tile = blk_m * BM;
    const int n_tile = blk_n * BN;
    const int M = int(p.m), N = int(p.n), K = int(p.k);
    const int k_tiles = (K + BK - 1) / BK;
    // Split-K: blockIdx.z picks a proportional k-tile range. The tile grid alone
    // leaves a shallow product a fraction of the machine, and there is no third
    // axis left to cut.
    const int bsz = int(p.batch > 0 ? p.batch : 1);
    const int splits = int(gridDim.z) / bsz;
    const int batch = int(blockIdx.z) / splits;
    const int split = int(blockIdx.z) - batch * splits;
    const int kt_begin = int(int64_t(k_tiles) * split / splits);
    const int kt_end = int(int64_t(k_tiles) * (split + 1) / splits);
    if (kt_begin >= kt_end) {
        return;
    }

    // Batch offsets resolved once; a broadcast axis carries stride 0.
    const Elem* const A =
        static_cast<const Elem*>(p.a) + f16_batch_offset(p.bsize, p.a_bstr, p.batch_rank, batch);
    const Elem* const B =
        static_cast<const Elem*>(p.b) + f16_batch_offset(p.bsize, p.b_bstr, p.batch_rank, batch);
    Elem* const C =
        static_cast<Elem*>(p.c) + f16_batch_offset(p.bsize, p.c_bstr, p.batch_rank, batch);

    /// The residual is this slice's, so it rides the same batch offset C does.
    /// The exact-GELU table is a `__device__` symbol of this translation unit,
    /// so its address can only be taken here -- a host-side reference to it is
    /// the host address, which faults the moment the epilogue reads it.
    GemmEpilogue epi =
        gemm_epilogue_for_batch<Elem>(p.epi, p.bsize, p.r_bstr, p.batch_rank, batch);
    epi.act_lut = kGeluPhiLut;

    // gmem -> smem: one 16 B vector per thread per pass. A k row is BK/8 vectors
    // wide, so a pass covers threads/(BK/8) rows and the panel takes BM divided
    // by that many passes. B arrives transposed, so both panels are [rows][k].
    constexpr int kVecPerRow = S::kVecPerRow;
    constexpr int kRowsPerPass = S::kRowsPerPass;
    const int vrow = tid / kVecPerRow;
    const int vcol = (tid % kVecPerRow) * 8;
    // m-major A: one 8-wide vector of every `mRowStep`-th k row.
    constexpr int kMVecPerRow = BM / 8;
    constexpr int mRowStep = S::threads / kMVecPerRow;
    const int mCol = (tid % kMVecPerRow) * 8;
    const int mRow0 = tid / kMVecPerRow;

    constexpr int kNVec = BN / 8; // 16 B vectors along one B row of the NN panel
    // One call is one committed group, whether or not it copies anything: the
    // wait's group count has to stay uniform when a split runs dry near its end.
    auto fill = [&](int kt, int stage) {
        if (kt >= kt_end) {
            cp_async_commit_group();
            return;
        }
        const int k0 = kt * BK;
        Elem* const sA = sAbase + stage * S::kAMax;
        Elem* const sB = sBbase + stage * S::kBMax;
        // Interior tiles need no bounds test at all; the per-vector tests were
        // what took 13% off the f32 sibling until they were split out here.
        const bool kFull = k0 + BK <= K;
        const bool aFull = kFull && m_tile + BM <= M;
        const bool bFull = kFull && n_tile + BN <= N;
        if constexpr (!TransB) {
            // B arrives `[k][n]`: a vector is eight consecutive n of one k row
            // -- or four, or two, when the row pitch only meets the 8 B or 4 B
            // bound. The copy is still async and the warp's addresses are still
            // consecutive, which is what the scalar path below loses.
            if (bFull && p.bvec == 16) {
                for (int i = tid; i < BK * kNVec; i += S::threads) {
                    const int kr = i / kNVec;
                    const int nv = i - kr * kNVec;
                    cp_async_ca_16B(&sB[f16_swz_n<S>(kr, nv * 8)],
                                    B + int64_t(k0 + kr) * p.ldb + n_tile + nv * 8);
                }
            } else if (bFull && p.bvec == 8) {
                constexpr int kNB = BN / 4;
                for (int i = tid; i < BK * kNB; i += S::threads) {
                    const int kr = i / kNB;
                    const int nv = (i - kr * kNB) * 4;
                    cp_async_ca_8B(&sB[f16_swz_n<S>(kr, nv)],
                                   B + int64_t(k0 + kr) * p.ldb + n_tile + nv);
                }
            } else if (bFull && p.bvec == 4) {
                constexpr int kNB = BN / 2;
                for (int i = tid; i < BK * kNB; i += S::threads) {
                    const int kr = i / kNB;
                    const int nv = (i - kr * kNB) * 2;
                    cp_async_ca_4B(&sB[f16_swz_n<S>(kr, nv)],
                                   B + int64_t(k0 + kr) * p.ldb + n_tile + nv);
                }
            } else
                for (int i = tid; i < BK * kNVec; i += S::threads) {
                    const int kr = i / kNVec;
                    const int nv = i - kr * kNVec;
                    const int kk = k0 + kr;
                    const int nn = n_tile + nv * 8;
                    if (p.bvec == 16 && kk < K && nn + 8 <= N) {
                        cp_async_ca_16B(&sB[f16_swz_n<S>(kr, nv * 8)],
                                        B + int64_t(kk) * p.ldb + nn);
                    } else {
                        for (int t = 0; t < 8; ++t) {
                            sB[f16_swz_n<S>(kr, nv * 8 + t)] =
                                (kk < K && nn + t < N) ? B[int64_t(kk) * p.ldb + nn + t] :
                                                         gemm_zero<Elem>();
                        }
                    }
                }
        }
        if constexpr (!TransA) {
            if (aFull && p.avec == 16) {
#pragma unroll
                for (int r = 0; r < BM / kRowsPerPass; ++r) {
                    const int row = vrow + r * kRowsPerPass;
                    cp_async_ca_16B(&sA[f16_swz<S>(row, vcol)],
                                    A + int64_t(m_tile + row) * p.lda + k0 + vcol);
                }
            } else if (aFull && p.avec == 8) {
                constexpr int kNA = BK / 4;
                for (int i = tid; i < BM * kNA; i += S::threads) {
                    const int row = i / kNA;
                    const int kk = (i - row * kNA) * 4;
                    cp_async_ca_8B(&sA[f16_swz<S>(row, kk)],
                                   A + int64_t(m_tile + row) * p.lda + k0 + kk);
                }
            } else if (aFull && p.avec == 4) {
                constexpr int kNA = BK / 2;
                for (int i = tid; i < BM * kNA; i += S::threads) {
                    const int row = i / kNA;
                    const int kk = (i - row * kNA) * 2;
                    cp_async_ca_4B(&sA[f16_swz<S>(row, kk)],
                                   A + int64_t(m_tile + row) * p.lda + k0 + kk);
                }
            } else {
#pragma unroll
                for (int r = 0; r < BM / kRowsPerPass; ++r) {
                    const int row = vrow + r * kRowsPerPass;
                    const int am = m_tile + row;
                    if (p.avec == 16 && am < M && k0 + vcol + 8 <= K) {
                        cp_async_ca_16B(&sA[f16_swz<S>(row, vcol)],
                                        A + int64_t(am) * p.lda + k0 + vcol);
                    } else {
                        for (int t = 0; t < 8; ++t) {
                            sA[f16_swz<S>(row, vcol + t)] =
                                (am < M && k0 + vcol + t < K) ?
                                    A[int64_t(am) * p.lda + k0 + vcol + t] :
                                    gemm_zero<Elem>();
                        }
                    }
                }
            }
        } else {
            // A arrives `[k][m]`: a vector is eight consecutive m of one k row,
            // and the panel keeps that order, so the copy stays async.
            for (int kr = mRow0; kr < BK; kr += mRowStep) {
                const int kk = k0 + kr;
                const int gm = m_tile + mCol;
                if (p.avec == 16 && (aFull || (kk < K && gm + 8 <= M))) {
                    cp_async_ca_16B(&sA[f16_swz_t<S>(kr, mCol)], A + int64_t(kk) * p.lda + gm);
                } else {
                    for (int t = 0; t < 8; ++t) {
                        sA[f16_swz_t<S>(kr, mCol + t)] = (kk < K && gm + t < M) ?
                                                                A[int64_t(kk) * p.lda + gm + t] :
                                                                gemm_zero<Elem>();
                    }
                }
            }
        }
        // The two panels are not the same height: a CTA wider than it is tall
        // (128x256) has twice the B rows of A, so each panel walks its own.
        if constexpr (TransB) {
            if (bFull && p.bvec == 16) {
#pragma unroll
                for (int r = 0; r < BN / kRowsPerPass; ++r) {
                    const int row = vrow + r * kRowsPerPass;
                    cp_async_ca_16B(&sB[f16_swz<S>(row, vcol)],
                                    B + int64_t(n_tile + row) * p.ldb + k0 + vcol);
                }
            } else
#pragma unroll
                for (int r = 0; r < BN / kRowsPerPass; ++r) {
                    const int row = vrow + r * kRowsPerPass;
                    const int an = n_tile + row;
                    if (p.bvec == 16 && an < N && k0 + vcol + 8 <= K) {
                        cp_async_ca_16B(&sB[f16_swz<S>(row, vcol)],
                                        B + int64_t(an) * p.ldb + k0 + vcol);
                    } else {
                        for (int t = 0; t < 8; ++t) {
                            sB[f16_swz<S>(row, vcol + t)] =
                                (an < N && k0 + vcol + t < K) ?
                                    B[int64_t(an) * p.ldb + k0 + vcol + t] :
                                    gemm_zero<Elem>();
                        }
                    }
                }
        }
        cp_async_commit_group();
    };

    float acc[MA][NA][4];
#pragma unroll
    for (int i = 0; i < MA; ++i)
#pragma unroll
        for (int j = 0; j < NA; ++j)
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                acc[i][j][t] = 0.0f;
            }

    // Prime every stage but one; the loop then keeps exactly ST groups in flight,
    // so `wait_group<ST-1>` retires precisely the tile about to be consumed.
#pragma unroll
    for (int t = 0; t < ST - 1; ++t) {
        fill(kt_begin + t, (kt_begin + t) % ST);
    }
    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const int stage = kt % ST;
        // One barrier a tile: the wait retires this tile's group, the barrier
        // then publishes it and retires every warp's reads of the tile before
        // it -- whose stage is the one the fill now overwrites.
        cp_async_wait_group<ST - 2>();
        __syncthreads();
        fill(kt + ST - 1, (kt + ST - 1) % ST);

        f16_gemm_tile<S, Elem, TransA, TransB>(sAbase + stage * S::kAMax,
                                                    sBbase + stage * S::kBMax, warp_m, warp_n,
                                                    lane, acc);
    }
    f16_gemm_writeback<S, Elem>(p, smem, m_tile, n_tile, warp_m, warp_n, lane, C, epi, acc);
}

/// Sum the split-K planes and write the destination, one thread per element.
template <class Elem> __global__ void f16_gemm_reduce_kernel(F16Params p)
{
    const int64_t plane = int64_t(p.m) * p.n;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= plane) {
        return;
    }
    const int splits = int(gridDim.y);
    const int m = int(idx / p.n);
    const int n = int(idx - int64_t(m) * p.n);
    for (int64_t b = 0; b < p.batch; ++b) {
        float sum = 0.0f;
        for (int s = 0; s < splits; ++s) {
            sum += p.partial[(b * splits + s) * plane + idx];
        }
        Elem* const dst =
            static_cast<Elem*>(p.c) + f16_batch_offset(p.bsize, p.c_bstr, p.batch_rank, b) +
            int64_t(m) * p.ldc;
        GemmEpilogue epi =
            gemm_epilogue_for_batch<Elem>(p.epi, p.bsize, p.r_bstr, p.batch_rank, b);
        epi.act_lut = kGeluPhiLut;
        dst[n] = gemm_from_float<Elem>(gemm_epilogue_element<Elem>(epi, sum, m, n, dst));
    }
}


/// The candidate tiles, in the order a sweep reports them. The list is the
/// search's menu, not a ranking: the automatic pick is Tile5 or Tile7 below,
/// chosen by how deep the grid is, and the rows here are the arms that were
/// measured against it. Tile0 is the 64x64
/// warp tile on a 2x2 grid -- doubling the warp's n span halves the ldmatrix
/// traffic per MAC, and on two CTAs of 128 threads that trade is a clear win at
/// every size past a few hundred square (4096^3: 4.39 ms against 5.38 for the
/// 64x32 tile and 7.07 for the tiled engine it replaced).
using Tile0 = F16TileShape<64, 64, 2, 2, 32, 3>;
using Tile1 = F16TileShape<64, 32, 2, 4, 32, 3>;
using Tile2 = F16TileShape<64, 32, 1, 4, 32, 3>;
/// The winning tile under the search's other two switches: a skewed panel
/// instead of the XOR swizzle, and an unstaged epilogue.
using Tile3 = F16TileShape<64, 64, 2, 2, 32, 3, 0, true>;
using Tile4 = F16TileShape<64, 64, 2, 2, 32, 3, 1, false>;
/// The shallow-grid tile, the same fix f32 needed: a 64x64 CTA of 128 threads
/// with a 32x32 warp tile, so the accumulators are 32 floats and four blocks
/// live on an SM (24.6 KB of panels each). A 2048^3 square then has 1024 blocks
/// instead of 256, which is what fills the machine there.
using Tile5 = F16TileShape<32, 32, 2, 2, 32, 3, 1, true, 4>;
/// The wide-CTA arm: the shallow row's 32x32 warp tile on a 4x4 warp grid, so
/// the CTA is 128x128 on 512 threads and A/B are re-read a quarter as often.
/// It loses on this card, everywhere -- 4096^3 TN 5.77 ms against 4.69 for
/// Tile7, 2048^3 0.761 against 0.664 -- because 49 KB of panels allow one CTA
/// an SM, and the block-wide barrier every k tile then stalls all 16 warps
/// with no second CTA to run. Kept as the sweep's arm, not as a candidate.
using Tile6 = F16TileShape<32, 32, 4, 4, 32, 3, 1, true, 1, 8>;
/// The production tile with the strip rasterization: same 64x64 CTA and same
/// four-resident footprint, only the CTA order changes, so the strip's B panels
/// are still in L2 when the next m tile asks for them.
using Tile7 = F16TileShape<32, 32, 2, 2, 32, 3, 1, true, 4, 8>;
struct TileDesc {
    int bm, bn, bk, threads, smem_bytes, min_blocks;
};

constexpr int kTileCount = 8;
constexpr TileDesc kTileTable[kTileCount] = {
    {Tile0::BM, Tile0::BN, Tile0::BK, Tile0::threads, Tile0::kSmemBytes, Tile0::MinBlocks},
    {Tile1::BM, Tile1::BN, Tile1::BK, Tile1::threads, Tile1::kSmemBytes, Tile1::MinBlocks},
    {Tile2::BM, Tile2::BN, Tile2::BK, Tile2::threads, Tile2::kSmemBytes, Tile2::MinBlocks},
    {Tile3::BM, Tile3::BN, Tile3::BK, Tile3::threads, Tile3::kSmemBytes, Tile3::MinBlocks},
    {Tile4::BM, Tile4::BN, Tile4::BK, Tile4::threads, Tile4::kSmemBytes, Tile4::MinBlocks},
    {Tile5::BM, Tile5::BN, Tile5::BK, Tile5::threads, Tile5::kSmemBytes, Tile5::MinBlocks},
    {Tile6::BM, Tile6::BN, Tile6::BK, Tile6::threads, Tile6::kSmemBytes, Tile6::MinBlocks},
    {Tile7::BM, Tile7::BN, Tile7::BK, Tile7::threads, Tile7::kSmemBytes, Tile7::MinBlocks},
};

/// The automatic row: the shallow-grid tile (a 32x32 warp tile on four warps,
/// four blocks to an SM) plus the strip rasterization. The raster is worth 8%
/// at 4096^3 and costs nothing at 1024^3, so it ships on the production row;
/// Tile5 stays in the menu as its no-raster twin for the sweep.
constexpr int kF16TileAuto = 7;
/// The same tile with the plain (m, n) walk, and the grid size past which the
/// strip order pays. A CTA re-reads its A panel at every n tile, so the walk
/// only matters when the grid is deep enough that those re-reads fall out of
/// L2: on the ONNX shapes every product under six resident waves runs 3-9%
/// faster without the raster (a 396-block 1370x1152x384 by 7%), while the
/// 5654-block attention QK -- 16440x1370 at K = 64, where A is 45 MB of
/// re-reads -- runs 78% faster with it.
constexpr int kF16TilePlain = 5;
constexpr int kF16RasterWaves = 6;

/// Queried once per process; 0 when unavailable.
inline int f16_sm_count()
{
    static const int count = [] {
        int dev = 0;
        int n = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            return 0;
        }
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
            return 0;
        }
        return n;
    }();
    return count;
}

inline int64_t f16_l2_bytes()
{
    static const int64_t bytes = [] {
        int dev = 0;
        int n = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            return int64_t{0};
        }
        if (cudaDeviceGetAttribute(&n, cudaDevAttrL2CacheSize, dev) != cudaSuccess) {
            return int64_t{0};
        }
        return int64_t(n);
    }();
    return bytes;
}

/// A private pool for the planes. The default pool releases on every free, which
/// on WDDM costs milliseconds per pair; this one keeps 128 MiB resident.
inline cudaMemPool_t f16_pool()
{
    static const cudaMemPool_t pool = [] {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            return cudaMemPool_t{};
        }
        cudaMemPoolProps props{};
        props.allocType = cudaMemAllocationTypePinned;
        props.handleTypes = cudaMemHandleTypeNone;
        props.location.type = cudaMemLocationTypeDevice;
        props.location.id = dev;
        cudaMemPool_t p = nullptr;
        if (cudaMemPoolCreate(&p, &props) != cudaSuccess) {
            cudaGetLastError();
            return cudaMemPool_t{};
        }
        unsigned long long keep = 128ull << 20;
        cudaMemPoolSetAttribute(p, cudaMemPoolAttrReleaseThreshold, &keep);
        return p;
    }();
    return pool;
}

inline void* f16_alloc(int64_t bytes, cudaStream_t stream)
{
    if (bytes <= 0) {
        return nullptr;
    }
    void* ptr = nullptr;
    const cudaMemPool_t pool = f16_pool();
    if (pool != nullptr &&
        cudaMallocFromPoolAsync(&ptr, size_t(bytes), pool, stream) == cudaSuccess) {
        return ptr;
    }
    cudaGetLastError();
    if (cudaMalloc(&ptr, size_t(bytes)) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    return ptr;
}

inline void f16_free(void* ptr, cudaStream_t stream)
{
    if (ptr == nullptr) {
        return;
    }
    if (cudaFreeAsync(ptr, stream) == cudaSuccess) {
        return;
    }
    cudaGetLastError();
    cudaFree(ptr);
}

/// How many k ranges to cut. The split exists to fill the machine, so the grid
/// is measured against the tile's *resident slots* (`SMs x blocks per SM`), not
/// against the SM count: a 64x64 CTA that lives four to an SM makes 152 slots
/// on this card, and a 64-block decode grid is 42% of one wave, not "full".
/// The planes are the price -- every split writes an f32 plane and the reduce
/// reads it back -- so the cut is taken only when the grid is under half a wave
/// and the product is deep enough that each split still has a steady state: at
/// least 24 k tiles to cut at all, and at least twelve per split. That is what
/// the ONNX shapes measure -- 197x768x3072 (48 blocks, K=3072) gains 33% cut
/// four ways, while 196x1152x384 (72 blocks, K=384) loses 26% cut two, and a
/// shallow product like the attention QK (K=64) loses outright.
inline int f16_splits(const F16Call& call, const TileDesc& tile)
{
    const int forced = detail::splitk_env();
    if (forced == 0) {
        return 1;
    }
    // The reduce pass now applies the whole operator epilogue per element --
    // bias, beta·C, clamp, activation, the residual, the Q→DQ round trip --
    // exactly as the single-pass write-back does. That is what lets a product
    // with a fused residual split: the ViT mlp.3 (197x768x3072, its Add folded
    // in as the residual) runs 0.124 ms whole and 0.090 cut four ways.
    constexpr int64_t kMaxPlaneBytes = int64_t{64} << 20;
    const int64_t m_tiles = (call.m + tile.bm - 1) / tile.bm;
    const int64_t n_tiles = (call.n + tile.bn - 1) / tile.bn;
    // The grid is m x n x batch: a small matrix with a large batch already
    // fills the machine, and counting only its own tiles used to cut a split
    // the batch had made unnecessary (measured: 64x64x128 at batch 1024,
    // 1.03 ms split against 0.129 whole; 64x64x128 at batch 32, 0.037 against
    // 0.017).
    const int64_t batch = call.batch > 0 ? call.batch : 1;
    const int64_t blocks = m_tiles * n_tiles * batch;
    const int64_t k_tiles = (call.k + tile.bk - 1) / tile.bk;
    if (k_tiles < 2) {
        return 1;
    }
    if (forced > 1) {
        return int(std::max<int64_t>(1, std::min<int64_t>(forced, std::min<int64_t>(k_tiles, 16))));
    }
    const int sm = f16_sm_count();
    if (sm <= 0 || blocks <= 0) {
        return 1;
    }
    const int64_t slots = int64_t(sm) * std::max(tile.min_blocks, 1);
    if (blocks * 2 > slots || k_tiles < 24) {
        return 1;
    }

    int64_t splits = std::min<int64_t>((slots + blocks - 1) / blocks, 16);
    splits = std::min<int64_t>(splits, 4);
    splits = std::min<int64_t>(splits, k_tiles / 12);
    const int64_t plane = int64_t(call.m) * call.n * int64_t(sizeof(float));
    const int64_t l2 = f16_l2_bytes();
    if (l2 > 0) {
        splits = std::min<int64_t>(splits, std::max<int64_t>(l2 * 9 / 8 / plane, 1));
    }
    while (splits > 1 && splits * plane > kMaxPlaneBytes) {
        splits /= 2;
    }
    if (splits < 2) {
        return 1;
    }
    // A square product's planes are f32 against f16 operands, so the starved
    // branch still needs its bound: 128^3 and 256^3 (planes 16-32x the
    // operands) measured 1.97x and 1.63x slower cut than uncut. The k-tile
    // floor above already excludes both (4 and 8 tiles).
    const int64_t partial_bytes = int64_t{8} * splits * plane; // f32 write + read
    const int64_t operand_bytes = int64_t{2} * call.k * (int64_t(call.m) + call.n);
    return partial_bytes <= operand_bytes * 8 ? int(splits) : 1;
}

/// The grid gate. Below a full wave this kernel's per-block cost -- the panel
/// fill and the staged epilogue -- is what dominates, and the narrow-m loop is
/// ahead there (256^2: 0.0205 ms against 0.0151).
/// Once the tile grid fills the machine the trade reverses hard (4096^3: 5.03 ms
/// against 8.36), so that is the line. An explicit tile skips the gate: it is
/// how a sweep reaches every shape.
inline bool f16_grid_fills(const F16Call& call, const TileDesc& tile)
{
    const int sm = f16_sm_count();
    if (sm <= 0) {
        return true;
    }
    const int64_t blocks = ((call.m + tile.bm - 1) / tile.bm) * ((call.n + tile.bn - 1) / tile.bn);
    return blocks >= int64_t(sm);
}

/// A dynamic shared memory request above 48 KB needs the opt-in, once per
/// instantiation; a static `__shared__` array could not carry these tiles.
template <class S, class Elem> bool f16_prepare()
{
    static const bool ok = [] {
        const int bytes = S::kSmemBytes;
        const auto set = [bytes](const void* fn) {
            return cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) ==
                   cudaSuccess;
        };
        if (!set(reinterpret_cast<const void*>(&f16_gemm_kernel<S, Elem, true, true>)) ||
            !set(reinterpret_cast<const void*>(&f16_gemm_kernel<S, Elem, true, false>)) ||
            !set(reinterpret_cast<const void*>(&f16_gemm_kernel<S, Elem, false, true>)) ||
            !set(reinterpret_cast<const void*>(&f16_gemm_kernel<S, Elem, false, false>))) {
            cudaGetLastError();
            return false;
        }
        return true;
    }();
    return ok;
}

template <class S, class Elem> bool f16_run(const F16Call& call, cudaStream_t stream)
{
    if (!f16_prepare<S, Elem>()) {
        return false;
    }

    F16Params q;
    q.a = call.a;
    q.b = call.b;
    q.c = call.c;
    q.m = call.m;
    q.n = call.n;
    q.k = call.k;
    q.lda = call.lda;
    q.ldb = call.ldb;
    q.ldc = call.ldc;
    q.alpha = call.alpha;
    q.epi.bias = call.bias;
    q.epi.bias_row = call.bias_row;
    q.epi.alpha = call.alpha;
    q.epi.beta = call.beta;
    q.epi.residual = call.residual;
    q.epi.ldr = call.ldr;
    q.epi.type = static_cast<EpilogueActivateType>(call.epilogue);
    q.epi.ep_alpha = call.ep_alpha;
    q.epi.ep_beta = call.ep_beta;
    q.epi.min_clip = call.min_clip;
    q.epi.max_clip = call.max_clip;
    q.epi.qdq = call.qdq;
    q.batch_rank = call.batch_rank;
    q.batch = call.batch > 0 ? call.batch : 1;
    q.vec = call.vec;
    q.avec = call.avec;
    q.bvec = call.bvec;
    for (int d = 0; d < 4; ++d) {
        q.bsize[d] = call.bsize[d];
        q.a_bstr[d] = call.a_bstr[d];
        q.b_bstr[d] = call.b_bstr[d];
        q.c_bstr[d] = call.c_bstr[d];
        q.r_bstr[d] = call.r_bstr[d];
    }

    const dim3 grid(unsigned((call.m + S::BM - 1) / S::BM), unsigned((call.n + S::BN - 1) / S::BN),
                    1);
    constexpr int kLaunchSmem = S::kSmemBytes;
    const TileDesc tile{S::BM, S::BN, S::BK, S::threads, S::kSmemBytes, S::MinBlocks};
    int splits = f16_splits(call, tile);
    float* partial = nullptr;
    if (splits > 1) {
        partial = static_cast<float*>(f16_alloc(
            int64_t(splits) * q.batch * call.m * call.n * int64_t(sizeof(float)), stream));
        if (partial == nullptr) {
            splits = 1;
        }
    }

    const auto launch = [&](const dim3& g) {
        if (call.trans_a && call.trans_b) {
            f16_gemm_kernel<S, Elem, true, true><<<g, S::threads, kLaunchSmem, stream>>>(q);
        } else if (call.trans_a) {
            f16_gemm_kernel<S, Elem, true, false><<<g, S::threads, kLaunchSmem, stream>>>(q);
        } else if (call.trans_b) {
            f16_gemm_kernel<S, Elem, false, true><<<g, S::threads, kLaunchSmem, stream>>>(q);
        } else {
            f16_gemm_kernel<S, Elem, false, false><<<g, S::threads, kLaunchSmem, stream>>>(q);
        }
    };
    if (splits > 1) {
        const dim3 sgrid(grid.x, grid.y, unsigned(splits * q.batch));
        q.partial = partial;
        launch(sgrid);
        constexpr int kThreads = 256;
        const int64_t plane = int64_t(call.m) * call.n;
        const dim3 rgrid(unsigned((plane + kThreads - 1) / kThreads), unsigned(splits), 1);
        f16_gemm_reduce_kernel<Elem><<<rgrid, kThreads, 0, stream>>>(q);
        f16_free(partial, stream);
        return cudaGetLastError() == cudaSuccess;
    }

    launch(dim3(grid.x, grid.y, unsigned(q.batch)));
    return cudaGetLastError() == cudaSuccess;
}

/// The tile menu, per element type: one instantiation per (tile, pose).
/// The menu in two halves. Each half is instantiated in its own translation
/// unit, so the eight shapes a half expands to (four poses, two transposes)
/// build beside the other halves instead of after them.
template <class Elem>
inline bool f16_dispatch_lo(const F16Call& call, int tile, cudaStream_t stream)
{
    switch (tile) {
    case 0:
        return f16_run<Tile0, Elem>(call, stream);
    case 1:
        return f16_run<Tile1, Elem>(call, stream);
    case 2:
        return f16_run<Tile2, Elem>(call, stream);
    default:
        return false;
    }
}

template <class Elem>
inline bool f16_dispatch_hi(const F16Call& call, int tile, cudaStream_t stream)
{
    switch (tile) {
    case 3:
        return f16_run<Tile3, Elem>(call, stream);
    case 4:
        return f16_run<Tile4, Elem>(call, stream);
    case 5:
        return f16_run<Tile5, Elem>(call, stream);
    case 6:
        return f16_run<Tile6, Elem>(call, stream);
    case 7:
        return f16_run<Tile7, Elem>(call, stream);
    default:
        return false;
    }
}

} // namespace nnops::backend::cuda
