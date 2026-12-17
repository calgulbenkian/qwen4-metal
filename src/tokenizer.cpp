// Qwen4 byte-level BPE tokenizer + ChatML formatter. See tokenizer.hpp.
#include "tokenizer.hpp"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <limits>
#include <queue>

#include "json.hpp"

namespace q4m {

namespace {

void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

// Unicode 13.0 general-category ranges (generated once from Python
// unicodedata 13.0.0): {first, last, class} with class 1 = L*, 2 = M*,
// 3 = N*. Sorted and non-overlapping; uncovered code points are "other".
struct UniRange {
    uint32_t lo, hi;
    uint8_t cls;
};
const UniRange kUniRanges[] = {
    {0x30,0x39,3}, {0x41,0x5A,1}, {0x61,0x7A,1}, {0xAA,0xAA,1}, {0xB2,0xB3,3}, {0xB5,0xB5,1},
    {0xB9,0xB9,3}, {0xBA,0xBA,1}, {0xBC,0xBE,3}, {0xC0,0xD6,1}, {0xD8,0xF6,1}, {0xF8,0x2C1,1},
    {0x2C6,0x2D1,1}, {0x2E0,0x2E4,1}, {0x2EC,0x2EC,1}, {0x2EE,0x2EE,1}, {0x300,0x36F,2},
    {0x370,0x374,1}, {0x376,0x377,1}, {0x37A,0x37D,1}, {0x37F,0x37F,1}, {0x386,0x386,1},
    {0x388,0x38A,1}, {0x38C,0x38C,1}, {0x38E,0x3A1,1}, {0x3A3,0x3F5,1}, {0x3F7,0x481,1},
    {0x483,0x489,2}, {0x48A,0x52F,1}, {0x531,0x556,1}, {0x559,0x559,1}, {0x560,0x588,1},
    {0x591,0x5BD,2}, {0x5BF,0x5BF,2}, {0x5C1,0x5C2,2}, {0x5C4,0x5C5,2}, {0x5C7,0x5C7,2},
    {0x5D0,0x5EA,1}, {0x5EF,0x5F2,1}, {0x610,0x61A,2}, {0x620,0x64A,1}, {0x64B,0x65F,2},
    {0x660,0x669,3}, {0x66E,0x66F,1}, {0x670,0x670,2}, {0x671,0x6D3,1}, {0x6D5,0x6D5,1},
    {0x6D6,0x6DC,2}, {0x6DF,0x6E4,2}, {0x6E5,0x6E6,1}, {0x6E7,0x6E8,2}, {0x6EA,0x6ED,2},
    {0x6EE,0x6EF,1}, {0x6F0,0x6F9,3}, {0x6FA,0x6FC,1}, {0x6FF,0x6FF,1}, {0x710,0x710,1},
    {0x711,0x711,2}, {0x712,0x72F,1}, {0x730,0x74A,2}, {0x74D,0x7A5,1}, {0x7A6,0x7B0,2},
    {0x7B1,0x7B1,1}, {0x7C0,0x7C9,3}, {0x7CA,0x7EA,1}, {0x7EB,0x7F3,2}, {0x7F4,0x7F5,1},
    {0x7FA,0x7FA,1}, {0x7FD,0x7FD,2}, {0x800,0x815,1}, {0x816,0x819,2}, {0x81A,0x81A,1},
    {0x81B,0x823,2}, {0x824,0x824,1}, {0x825,0x827,2}, {0x828,0x828,1}, {0x829,0x82D,2},
    {0x840,0x858,1}, {0x859,0x85B,2}, {0x860,0x86A,1}, {0x8A0,0x8B4,1}, {0x8B6,0x8C7,1},
    {0x8D3,0x8E1,2}, {0x8E3,0x903,2}, {0x904,0x939,1}, {0x93A,0x93C,2}, {0x93D,0x93D,1},
    {0x93E,0x94F,2}, {0x950,0x950,1}, {0x951,0x957,2}, {0x958,0x961,1}, {0x962,0x963,2},
    {0x966,0x96F,3}, {0x971,0x980,1}, {0x981,0x983,2}, {0x985,0x98C,1}, {0x98F,0x990,1},
    {0x993,0x9A8,1}, {0x9AA,0x9B0,1}, {0x9B2,0x9B2,1}, {0x9B6,0x9B9,1}, {0x9BC,0x9BC,2},
    {0x9BD,0x9BD,1}, {0x9BE,0x9C4,2}, {0x9C7,0x9C8,2}, {0x9CB,0x9CD,2}, {0x9CE,0x9CE,1},
    {0x9D7,0x9D7,2}, {0x9DC,0x9DD,1}, {0x9DF,0x9E1,1}, {0x9E2,0x9E3,2}, {0x9E6,0x9EF,3},
    {0x9F0,0x9F1,1}, {0x9F4,0x9F9,3}, {0x9FC,0x9FC,1}, {0x9FE,0x9FE,2}, {0xA01,0xA03,2},
    {0xA05,0xA0A,1}, {0xA0F,0xA10,1}, {0xA13,0xA28,1}, {0xA2A,0xA30,1}, {0xA32,0xA33,1},
    {0xA35,0xA36,1}, {0xA38,0xA39,1}, {0xA3C,0xA3C,2}, {0xA3E,0xA42,2}, {0xA47,0xA48,2},
    {0xA4B,0xA4D,2}, {0xA51,0xA51,2}, {0xA59,0xA5C,1}, {0xA5E,0xA5E,1}, {0xA66,0xA6F,3},
    {0xA70,0xA71,2}, {0xA72,0xA74,1}, {0xA75,0xA75,2}, {0xA81,0xA83,2}, {0xA85,0xA8D,1},
    {0xA8F,0xA91,1}, {0xA93,0xAA8,1}, {0xAAA,0xAB0,1}, {0xAB2,0xAB3,1}, {0xAB5,0xAB9,1},
    {0xABC,0xABC,2}, {0xABD,0xABD,1}, {0xABE,0xAC5,2}, {0xAC7,0xAC9,2}, {0xACB,0xACD,2},
    {0xAD0,0xAD0,1}, {0xAE0,0xAE1,1}, {0xAE2,0xAE3,2}, {0xAE6,0xAEF,3}, {0xAF9,0xAF9,1},
    {0xAFA,0xAFF,2}, {0xB01,0xB03,2}, {0xB05,0xB0C,1}, {0xB0F,0xB10,1}, {0xB13,0xB28,1},
    {0xB2A,0xB30,1}, {0xB32,0xB33,1}, {0xB35,0xB39,1}, {0xB3C,0xB3C,2}, {0xB3D,0xB3D,1},
    {0xB3E,0xB44,2}, {0xB47,0xB48,2}, {0xB4B,0xB4D,2}, {0xB55,0xB57,2}, {0xB5C,0xB5D,1},
    {0xB5F,0xB61,1}, {0xB62,0xB63,2}, {0xB66,0xB6F,3}, {0xB71,0xB71,1}, {0xB72,0xB77,3},
    {0xB82,0xB82,2}, {0xB83,0xB83,1}, {0xB85,0xB8A,1}, {0xB8E,0xB90,1}, {0xB92,0xB95,1},
    {0xB99,0xB9A,1}, {0xB9C,0xB9C,1}, {0xB9E,0xB9F,1}, {0xBA3,0xBA4,1}, {0xBA8,0xBAA,1},
    {0xBAE,0xBB9,1}, {0xBBE,0xBC2,2}, {0xBC6,0xBC8,2}, {0xBCA,0xBCD,2}, {0xBD0,0xBD0,1},
    {0xBD7,0xBD7,2}, {0xBE6,0xBF2,3}, {0xC00,0xC04,2}, {0xC05,0xC0C,1}, {0xC0E,0xC10,1},
    {0xC12,0xC28,1}, {0xC2A,0xC39,1}, {0xC3D,0xC3D,1}, {0xC3E,0xC44,2}, {0xC46,0xC48,2},
    {0xC4A,0xC4D,2}, {0xC55,0xC56,2}, {0xC58,0xC5A,1}, {0xC60,0xC61,1}, {0xC62,0xC63,2},
    {0xC66,0xC6F,3}, {0xC78,0xC7E,3}, {0xC80,0xC80,1}, {0xC81,0xC83,2}, {0xC85,0xC8C,1},
    {0xC8E,0xC90,1}, {0xC92,0xCA8,1}, {0xCAA,0xCB3,1}, {0xCB5,0xCB9,1}, {0xCBC,0xCBC,2},
    {0xCBD,0xCBD,1}, {0xCBE,0xCC4,2}, {0xCC6,0xCC8,2}, {0xCCA,0xCCD,2}, {0xCD5,0xCD6,2},
    {0xCDE,0xCDE,1}, {0xCE0,0xCE1,1}, {0xCE2,0xCE3,2}, {0xCE6,0xCEF,3}, {0xCF1,0xCF2,1},
    {0xD00,0xD03,2}, {0xD04,0xD0C,1}, {0xD0E,0xD10,1}, {0xD12,0xD3A,1}, {0xD3B,0xD3C,2},
    {0xD3D,0xD3D,1}, {0xD3E,0xD44,2}, {0xD46,0xD48,2}, {0xD4A,0xD4D,2}, {0xD4E,0xD4E,1},
    {0xD54,0xD56,1}, {0xD57,0xD57,2}, {0xD58,0xD5E,3}, {0xD5F,0xD61,1}, {0xD62,0xD63,2},
    {0xD66,0xD78,3}, {0xD7A,0xD7F,1}, {0xD81,0xD83,2}, {0xD85,0xD96,1}, {0xD9A,0xDB1,1},
    {0xDB3,0xDBB,1}, {0xDBD,0xDBD,1}, {0xDC0,0xDC6,1}, {0xDCA,0xDCA,2}, {0xDCF,0xDD4,2},
    {0xDD6,0xDD6,2}, {0xDD8,0xDDF,2}, {0xDE6,0xDEF,3}, {0xDF2,0xDF3,2}, {0xE01,0xE30,1},
    {0xE31,0xE31,2}, {0xE32,0xE33,1}, {0xE34,0xE3A,2}, {0xE40,0xE46,1}, {0xE47,0xE4E,2},
    {0xE50,0xE59,3}, {0xE81,0xE82,1}, {0xE84,0xE84,1}, {0xE86,0xE8A,1}, {0xE8C,0xEA3,1},
    {0xEA5,0xEA5,1}, {0xEA7,0xEB0,1}, {0xEB1,0xEB1,2}, {0xEB2,0xEB3,1}, {0xEB4,0xEBC,2},
    {0xEBD,0xEBD,1}, {0xEC0,0xEC4,1}, {0xEC6,0xEC6,1}, {0xEC8,0xECD,2}, {0xED0,0xED9,3},
    {0xEDC,0xEDF,1}, {0xF00,0xF00,1}, {0xF18,0xF19,2}, {0xF20,0xF33,3}, {0xF35,0xF35,2},
    {0xF37,0xF37,2}, {0xF39,0xF39,2}, {0xF3E,0xF3F,2}, {0xF40,0xF47,1}, {0xF49,0xF6C,1},
    {0xF71,0xF84,2}, {0xF86,0xF87,2}, {0xF88,0xF8C,1}, {0xF8D,0xF97,2}, {0xF99,0xFBC,2},
    {0xFC6,0xFC6,2}, {0x1000,0x102A,1}, {0x102B,0x103E,2}, {0x103F,0x103F,1}, {0x1040,0x1049,3},
    {0x1050,0x1055,1}, {0x1056,0x1059,2}, {0x105A,0x105D,1}, {0x105E,0x1060,2}, {0x1061,0x1061,1},
    {0x1062,0x1064,2}, {0x1065,0x1066,1}, {0x1067,0x106D,2}, {0x106E,0x1070,1}, {0x1071,0x1074,2},
    {0x1075,0x1081,1}, {0x1082,0x108D,2}, {0x108E,0x108E,1}, {0x108F,0x108F,2}, {0x1090,0x1099,3},
    {0x109A,0x109D,2}, {0x10A0,0x10C5,1}, {0x10C7,0x10C7,1}, {0x10CD,0x10CD,1}, {0x10D0,0x10FA,1},
    {0x10FC,0x1248,1}, {0x124A,0x124D,1}, {0x1250,0x1256,1}, {0x1258,0x1258,1}, {0x125A,0x125D,1},
    {0x1260,0x1288,1}, {0x128A,0x128D,1}, {0x1290,0x12B0,1}, {0x12B2,0x12B5,1}, {0x12B8,0x12BE,1},
    {0x12C0,0x12C0,1}, {0x12C2,0x12C5,1}, {0x12C8,0x12D6,1}, {0x12D8,0x1310,1}, {0x1312,0x1315,1},
    {0x1318,0x135A,1}, {0x135D,0x135F,2}, {0x1369,0x137C,3}, {0x1380,0x138F,1}, {0x13A0,0x13F5,1},
    {0x13F8,0x13FD,1}, {0x1401,0x166C,1}, {0x166F,0x167F,1}, {0x1681,0x169A,1}, {0x16A0,0x16EA,1},
    {0x16EE,0x16F0,3}, {0x16F1,0x16F8,1}, {0x1700,0x170C,1}, {0x170E,0x1711,1}, {0x1712,0x1714,2},
    {0x1720,0x1731,1}, {0x1732,0x1734,2}, {0x1740,0x1751,1}, {0x1752,0x1753,2}, {0x1760,0x176C,1},
    {0x176E,0x1770,1}, {0x1772,0x1773,2}, {0x1780,0x17B3,1}, {0x17B4,0x17D3,2}, {0x17D7,0x17D7,1},
    {0x17DC,0x17DC,1}, {0x17DD,0x17DD,2}, {0x17E0,0x17E9,3}, {0x17F0,0x17F9,3}, {0x180B,0x180D,2},
    {0x1810,0x1819,3}, {0x1820,0x1878,1}, {0x1880,0x1884,1}, {0x1885,0x1886,2}, {0x1887,0x18A8,1},
    {0x18A9,0x18A9,2}, {0x18AA,0x18AA,1}, {0x18B0,0x18F5,1}, {0x1900,0x191E,1}, {0x1920,0x192B,2},
    {0x1930,0x193B,2}, {0x1946,0x194F,3}, {0x1950,0x196D,1}, {0x1970,0x1974,1}, {0x1980,0x19AB,1},
    {0x19B0,0x19C9,1}, {0x19D0,0x19DA,3}, {0x1A00,0x1A16,1}, {0x1A17,0x1A1B,2}, {0x1A20,0x1A54,1},
    {0x1A55,0x1A5E,2}, {0x1A60,0x1A7C,2}, {0x1A7F,0x1A7F,2}, {0x1A80,0x1A89,3}, {0x1A90,0x1A99,3},
    {0x1AA7,0x1AA7,1}, {0x1AB0,0x1AC0,2}, {0x1B00,0x1B04,2}, {0x1B05,0x1B33,1}, {0x1B34,0x1B44,2},
    {0x1B45,0x1B4B,1}, {0x1B50,0x1B59,3}, {0x1B6B,0x1B73,2}, {0x1B80,0x1B82,2}, {0x1B83,0x1BA0,1},
    {0x1BA1,0x1BAD,2}, {0x1BAE,0x1BAF,1}, {0x1BB0,0x1BB9,3}, {0x1BBA,0x1BE5,1}, {0x1BE6,0x1BF3,2},
    {0x1C00,0x1C23,1}, {0x1C24,0x1C37,2}, {0x1C40,0x1C49,3}, {0x1C4D,0x1C4F,1}, {0x1C50,0x1C59,3},
    {0x1C5A,0x1C7D,1}, {0x1C80,0x1C88,1}, {0x1C90,0x1CBA,1}, {0x1CBD,0x1CBF,1}, {0x1CD0,0x1CD2,2},
    {0x1CD4,0x1CE8,2}, {0x1CE9,0x1CEC,1}, {0x1CED,0x1CED,2}, {0x1CEE,0x1CF3,1}, {0x1CF4,0x1CF4,2},
    {0x1CF5,0x1CF6,1}, {0x1CF7,0x1CF9,2}, {0x1CFA,0x1CFA,1}, {0x1D00,0x1DBF,1}, {0x1DC0,0x1DF9,2},
    {0x1DFB,0x1DFF,2}, {0x1E00,0x1F15,1}, {0x1F18,0x1F1D,1}, {0x1F20,0x1F45,1}, {0x1F48,0x1F4D,1},
    {0x1F50,0x1F57,1}, {0x1F59,0x1F59,1}, {0x1F5B,0x1F5B,1}, {0x1F5D,0x1F5D,1}, {0x1F5F,0x1F7D,1},
    {0x1F80,0x1FB4,1}, {0x1FB6,0x1FBC,1}, {0x1FBE,0x1FBE,1}, {0x1FC2,0x1FC4,1}, {0x1FC6,0x1FCC,1},
    {0x1FD0,0x1FD3,1}, {0x1FD6,0x1FDB,1}, {0x1FE0,0x1FEC,1}, {0x1FF2,0x1FF4,1}, {0x1FF6,0x1FFC,1},
    {0x2070,0x2070,3}, {0x2071,0x2071,1}, {0x2074,0x2079,3}, {0x207F,0x207F,1}, {0x2080,0x2089,3},
    {0x2090,0x209C,1}, {0x20D0,0x20F0,2}, {0x2102,0x2102,1}, {0x2107,0x2107,1}, {0x210A,0x2113,1},
    {0x2115,0x2115,1}, {0x2119,0x211D,1}, {0x2124,0x2124,1}, {0x2126,0x2126,1}, {0x2128,0x2128,1},
    {0x212A,0x212D,1}, {0x212F,0x2139,1}, {0x213C,0x213F,1}, {0x2145,0x2149,1}, {0x214E,0x214E,1},
    {0x2150,0x2182,3}, {0x2183,0x2184,1}, {0x2185,0x2189,3}, {0x2460,0x249B,3}, {0x24EA,0x24FF,3},
    {0x2776,0x2793,3}, {0x2C00,0x2C2E,1}, {0x2C30,0x2C5E,1}, {0x2C60,0x2CE4,1}, {0x2CEB,0x2CEE,1},
    {0x2CEF,0x2CF1,2}, {0x2CF2,0x2CF3,1}, {0x2CFD,0x2CFD,3}, {0x2D00,0x2D25,1}, {0x2D27,0x2D27,1},
    {0x2D2D,0x2D2D,1}, {0x2D30,0x2D67,1}, {0x2D6F,0x2D6F,1}, {0x2D7F,0x2D7F,2}, {0x2D80,0x2D96,1},
    {0x2DA0,0x2DA6,1}, {0x2DA8,0x2DAE,1}, {0x2DB0,0x2DB6,1}, {0x2DB8,0x2DBE,1}, {0x2DC0,0x2DC6,1},
    {0x2DC8,0x2DCE,1}, {0x2DD0,0x2DD6,1}, {0x2DD8,0x2DDE,1}, {0x2DE0,0x2DFF,2}, {0x2E2F,0x2E2F,1},
    {0x3005,0x3006,1}, {0x3007,0x3007,3}, {0x3021,0x3029,3}, {0x302A,0x302F,2}, {0x3031,0x3035,1},
    {0x3038,0x303A,3}, {0x303B,0x303C,1}, {0x3041,0x3096,1}, {0x3099,0x309A,2}, {0x309D,0x309F,1},
    {0x30A1,0x30FA,1}, {0x30FC,0x30FF,1}, {0x3105,0x312F,1}, {0x3131,0x318E,1}, {0x3192,0x3195,3},
    {0x31A0,0x31BF,1}, {0x31F0,0x31FF,1}, {0x3220,0x3229,3}, {0x3248,0x324F,3}, {0x3251,0x325F,3},
    {0x3280,0x3289,3}, {0x32B1,0x32BF,3}, {0x3400,0x4DBF,1}, {0x4E00,0x9FFC,1}, {0xA000,0xA48C,1},
    {0xA4D0,0xA4FD,1}, {0xA500,0xA60C,1}, {0xA610,0xA61F,1}, {0xA620,0xA629,3}, {0xA62A,0xA62B,1},
    {0xA640,0xA66E,1}, {0xA66F,0xA672,2}, {0xA674,0xA67D,2}, {0xA67F,0xA69D,1}, {0xA69E,0xA69F,2},
    {0xA6A0,0xA6E5,1}, {0xA6E6,0xA6EF,3}, {0xA6F0,0xA6F1,2}, {0xA717,0xA71F,1}, {0xA722,0xA788,1},
    {0xA78B,0xA7BF,1}, {0xA7C2,0xA7CA,1}, {0xA7F5,0xA801,1}, {0xA802,0xA802,2}, {0xA803,0xA805,1},
    {0xA806,0xA806,2}, {0xA807,0xA80A,1}, {0xA80B,0xA80B,2}, {0xA80C,0xA822,1}, {0xA823,0xA827,2},
    {0xA82C,0xA82C,2}, {0xA830,0xA835,3}, {0xA840,0xA873,1}, {0xA880,0xA881,2}, {0xA882,0xA8B3,1},
    {0xA8B4,0xA8C5,2}, {0xA8D0,0xA8D9,3}, {0xA8E0,0xA8F1,2}, {0xA8F2,0xA8F7,1}, {0xA8FB,0xA8FB,1},
    {0xA8FD,0xA8FE,1}, {0xA8FF,0xA8FF,2}, {0xA900,0xA909,3}, {0xA90A,0xA925,1}, {0xA926,0xA92D,2},
    {0xA930,0xA946,1}, {0xA947,0xA953,2}, {0xA960,0xA97C,1}, {0xA980,0xA983,2}, {0xA984,0xA9B2,1},
    {0xA9B3,0xA9C0,2}, {0xA9CF,0xA9CF,1}, {0xA9D0,0xA9D9,3}, {0xA9E0,0xA9E4,1}, {0xA9E5,0xA9E5,2},
    {0xA9E6,0xA9EF,1}, {0xA9F0,0xA9F9,3}, {0xA9FA,0xA9FE,1}, {0xAA00,0xAA28,1}, {0xAA29,0xAA36,2},
    {0xAA40,0xAA42,1}, {0xAA43,0xAA43,2}, {0xAA44,0xAA4B,1}, {0xAA4C,0xAA4D,2}, {0xAA50,0xAA59,3},
    {0xAA60,0xAA76,1}, {0xAA7A,0xAA7A,1}, {0xAA7B,0xAA7D,2}, {0xAA7E,0xAAAF,1}, {0xAAB0,0xAAB0,2},
    {0xAAB1,0xAAB1,1}, {0xAAB2,0xAAB4,2}, {0xAAB5,0xAAB6,1}, {0xAAB7,0xAAB8,2}, {0xAAB9,0xAABD,1},
    {0xAABE,0xAABF,2}, {0xAAC0,0xAAC0,1}, {0xAAC1,0xAAC1,2}, {0xAAC2,0xAAC2,1}, {0xAADB,0xAADD,1},
    {0xAAE0,0xAAEA,1}, {0xAAEB,0xAAEF,2}, {0xAAF2,0xAAF4,1}, {0xAAF5,0xAAF6,2}, {0xAB01,0xAB06,1},
    {0xAB09,0xAB0E,1}, {0xAB11,0xAB16,1}, {0xAB20,0xAB26,1}, {0xAB28,0xAB2E,1}, {0xAB30,0xAB5A,1},
    {0xAB5C,0xAB69,1}, {0xAB70,0xABE2,1}, {0xABE3,0xABEA,2}, {0xABEC,0xABED,2}, {0xABF0,0xABF9,3},
    {0xAC00,0xD7A3,1}, {0xD7B0,0xD7C6,1}, {0xD7CB,0xD7FB,1}, {0xF900,0xFA6D,1}, {0xFA70,0xFAD9,1},
    {0xFB00,0xFB06,1}, {0xFB13,0xFB17,1}, {0xFB1D,0xFB1D,1}, {0xFB1E,0xFB1E,2}, {0xFB1F,0xFB28,1},
    {0xFB2A,0xFB36,1}, {0xFB38,0xFB3C,1}, {0xFB3E,0xFB3E,1}, {0xFB40,0xFB41,1}, {0xFB43,0xFB44,1},
    {0xFB46,0xFBB1,1}, {0xFBD3,0xFD3D,1}, {0xFD50,0xFD8F,1}, {0xFD92,0xFDC7,1}, {0xFDF0,0xFDFB,1},
    {0xFE00,0xFE0F,2}, {0xFE20,0xFE2F,2}, {0xFE70,0xFE74,1}, {0xFE76,0xFEFC,1}, {0xFF10,0xFF19,3},
    {0xFF21,0xFF3A,1}, {0xFF41,0xFF5A,1}, {0xFF66,0xFFBE,1}, {0xFFC2,0xFFC7,1}, {0xFFCA,0xFFCF,1},
    {0xFFD2,0xFFD7,1}, {0xFFDA,0xFFDC,1}, {0x10000,0x1000B,1}, {0x1000D,0x10026,1},
    {0x10028,0x1003A,1}, {0x1003C,0x1003D,1}, {0x1003F,0x1004D,1}, {0x10050,0x1005D,1},
    {0x10080,0x100FA,1}, {0x10107,0x10133,3}, {0x10140,0x10178,3}, {0x1018A,0x1018B,3},
    {0x101FD,0x101FD,2}, {0x10280,0x1029C,1}, {0x102A0,0x102D0,1}, {0x102E0,0x102E0,2},
    {0x102E1,0x102FB,3}, {0x10300,0x1031F,1}, {0x10320,0x10323,3}, {0x1032D,0x10340,1},
    {0x10341,0x10341,3}, {0x10342,0x10349,1}, {0x1034A,0x1034A,3}, {0x10350,0x10375,1},
    {0x10376,0x1037A,2}, {0x10380,0x1039D,1}, {0x103A0,0x103C3,1}, {0x103C8,0x103CF,1},
    {0x103D1,0x103D5,3}, {0x10400,0x1049D,1}, {0x104A0,0x104A9,3}, {0x104B0,0x104D3,1},
    {0x104D8,0x104FB,1}, {0x10500,0x10527,1}, {0x10530,0x10563,1}, {0x10600,0x10736,1},
    {0x10740,0x10755,1}, {0x10760,0x10767,1}, {0x10800,0x10805,1}, {0x10808,0x10808,1},
    {0x1080A,0x10835,1}, {0x10837,0x10838,1}, {0x1083C,0x1083C,1}, {0x1083F,0x10855,1},
    {0x10858,0x1085F,3}, {0x10860,0x10876,1}, {0x10879,0x1087F,3}, {0x10880,0x1089E,1},
    {0x108A7,0x108AF,3}, {0x108E0,0x108F2,1}, {0x108F4,0x108F5,1}, {0x108FB,0x108FF,3},
    {0x10900,0x10915,1}, {0x10916,0x1091B,3}, {0x10920,0x10939,1}, {0x10980,0x109B7,1},
    {0x109BC,0x109BD,3}, {0x109BE,0x109BF,1}, {0x109C0,0x109CF,3}, {0x109D2,0x109FF,3},
    {0x10A00,0x10A00,1}, {0x10A01,0x10A03,2}, {0x10A05,0x10A06,2}, {0x10A0C,0x10A0F,2},
    {0x10A10,0x10A13,1}, {0x10A15,0x10A17,1}, {0x10A19,0x10A35,1}, {0x10A38,0x10A3A,2},
    {0x10A3F,0x10A3F,2}, {0x10A40,0x10A48,3}, {0x10A60,0x10A7C,1}, {0x10A7D,0x10A7E,3},
    {0x10A80,0x10A9C,1}, {0x10A9D,0x10A9F,3}, {0x10AC0,0x10AC7,1}, {0x10AC9,0x10AE4,1},
    {0x10AE5,0x10AE6,2}, {0x10AEB,0x10AEF,3}, {0x10B00,0x10B35,1}, {0x10B40,0x10B55,1},
    {0x10B58,0x10B5F,3}, {0x10B60,0x10B72,1}, {0x10B78,0x10B7F,3}, {0x10B80,0x10B91,1},
    {0x10BA9,0x10BAF,3}, {0x10C00,0x10C48,1}, {0x10C80,0x10CB2,1}, {0x10CC0,0x10CF2,1},
    {0x10CFA,0x10CFF,3}, {0x10D00,0x10D23,1}, {0x10D24,0x10D27,2}, {0x10D30,0x10D39,3},
    {0x10E60,0x10E7E,3}, {0x10E80,0x10EA9,1}, {0x10EAB,0x10EAC,2}, {0x10EB0,0x10EB1,1},
    {0x10F00,0x10F1C,1}, {0x10F1D,0x10F26,3}, {0x10F27,0x10F27,1}, {0x10F30,0x10F45,1},
    {0x10F46,0x10F50,2}, {0x10F51,0x10F54,3}, {0x10FB0,0x10FC4,1}, {0x10FC5,0x10FCB,3},
    {0x10FE0,0x10FF6,1}, {0x11000,0x11002,2}, {0x11003,0x11037,1}, {0x11038,0x11046,2},
    {0x11052,0x1106F,3}, {0x1107F,0x11082,2}, {0x11083,0x110AF,1}, {0x110B0,0x110BA,2},
    {0x110D0,0x110E8,1}, {0x110F0,0x110F9,3}, {0x11100,0x11102,2}, {0x11103,0x11126,1},
    {0x11127,0x11134,2}, {0x11136,0x1113F,3}, {0x11144,0x11144,1}, {0x11145,0x11146,2},
    {0x11147,0x11147,1}, {0x11150,0x11172,1}, {0x11173,0x11173,2}, {0x11176,0x11176,1},
    {0x11180,0x11182,2}, {0x11183,0x111B2,1}, {0x111B3,0x111C0,2}, {0x111C1,0x111C4,1},
    {0x111C9,0x111CC,2}, {0x111CE,0x111CF,2}, {0x111D0,0x111D9,3}, {0x111DA,0x111DA,1},
    {0x111DC,0x111DC,1}, {0x111E1,0x111F4,3}, {0x11200,0x11211,1}, {0x11213,0x1122B,1},
    {0x1122C,0x11237,2}, {0x1123E,0x1123E,2}, {0x11280,0x11286,1}, {0x11288,0x11288,1},
    {0x1128A,0x1128D,1}, {0x1128F,0x1129D,1}, {0x1129F,0x112A8,1}, {0x112B0,0x112DE,1},
    {0x112DF,0x112EA,2}, {0x112F0,0x112F9,3}, {0x11300,0x11303,2}, {0x11305,0x1130C,1},
    {0x1130F,0x11310,1}, {0x11313,0x11328,1}, {0x1132A,0x11330,1}, {0x11332,0x11333,1},
    {0x11335,0x11339,1}, {0x1133B,0x1133C,2}, {0x1133D,0x1133D,1}, {0x1133E,0x11344,2},
    {0x11347,0x11348,2}, {0x1134B,0x1134D,2}, {0x11350,0x11350,1}, {0x11357,0x11357,2},
    {0x1135D,0x11361,1}, {0x11362,0x11363,2}, {0x11366,0x1136C,2}, {0x11370,0x11374,2},
    {0x11400,0x11434,1}, {0x11435,0x11446,2}, {0x11447,0x1144A,1}, {0x11450,0x11459,3},
    {0x1145E,0x1145E,2}, {0x1145F,0x11461,1}, {0x11480,0x114AF,1}, {0x114B0,0x114C3,2},
    {0x114C4,0x114C5,1}, {0x114C7,0x114C7,1}, {0x114D0,0x114D9,3}, {0x11580,0x115AE,1},
    {0x115AF,0x115B5,2}, {0x115B8,0x115C0,2}, {0x115D8,0x115DB,1}, {0x115DC,0x115DD,2},
    {0x11600,0x1162F,1}, {0x11630,0x11640,2}, {0x11644,0x11644,1}, {0x11650,0x11659,3},
    {0x11680,0x116AA,1}, {0x116AB,0x116B7,2}, {0x116B8,0x116B8,1}, {0x116C0,0x116C9,3},
    {0x11700,0x1171A,1}, {0x1171D,0x1172B,2}, {0x11730,0x1173B,3}, {0x11800,0x1182B,1},
    {0x1182C,0x1183A,2}, {0x118A0,0x118DF,1}, {0x118E0,0x118F2,3}, {0x118FF,0x11906,1},
    {0x11909,0x11909,1}, {0x1190C,0x11913,1}, {0x11915,0x11916,1}, {0x11918,0x1192F,1},
    {0x11930,0x11935,2}, {0x11937,0x11938,2}, {0x1193B,0x1193E,2}, {0x1193F,0x1193F,1},
    {0x11940,0x11940,2}, {0x11941,0x11941,1}, {0x11942,0x11943,2}, {0x11950,0x11959,3},
    {0x119A0,0x119A7,1}, {0x119AA,0x119D0,1}, {0x119D1,0x119D7,2}, {0x119DA,0x119E0,2},
    {0x119E1,0x119E1,1}, {0x119E3,0x119E3,1}, {0x119E4,0x119E4,2}, {0x11A00,0x11A00,1},
    {0x11A01,0x11A0A,2}, {0x11A0B,0x11A32,1}, {0x11A33,0x11A39,2}, {0x11A3A,0x11A3A,1},
    {0x11A3B,0x11A3E,2}, {0x11A47,0x11A47,2}, {0x11A50,0x11A50,1}, {0x11A51,0x11A5B,2},
    {0x11A5C,0x11A89,1}, {0x11A8A,0x11A99,2}, {0x11A9D,0x11A9D,1}, {0x11AC0,0x11AF8,1},
    {0x11C00,0x11C08,1}, {0x11C0A,0x11C2E,1}, {0x11C2F,0x11C36,2}, {0x11C38,0x11C3F,2},
    {0x11C40,0x11C40,1}, {0x11C50,0x11C6C,3}, {0x11C72,0x11C8F,1}, {0x11C92,0x11CA7,2},
    {0x11CA9,0x11CB6,2}, {0x11D00,0x11D06,1}, {0x11D08,0x11D09,1}, {0x11D0B,0x11D30,1},
    {0x11D31,0x11D36,2}, {0x11D3A,0x11D3A,2}, {0x11D3C,0x11D3D,2}, {0x11D3F,0x11D45,2},
    {0x11D46,0x11D46,1}, {0x11D47,0x11D47,2}, {0x11D50,0x11D59,3}, {0x11D60,0x11D65,1},
    {0x11D67,0x11D68,1}, {0x11D6A,0x11D89,1}, {0x11D8A,0x11D8E,2}, {0x11D90,0x11D91,2},
    {0x11D93,0x11D97,2}, {0x11D98,0x11D98,1}, {0x11DA0,0x11DA9,3}, {0x11EE0,0x11EF2,1},
    {0x11EF3,0x11EF6,2}, {0x11FB0,0x11FB0,1}, {0x11FC0,0x11FD4,3}, {0x12000,0x12399,1},
    {0x12400,0x1246E,3}, {0x12480,0x12543,1}, {0x13000,0x1342E,1}, {0x14400,0x14646,1},
    {0x16800,0x16A38,1}, {0x16A40,0x16A5E,1}, {0x16A60,0x16A69,3}, {0x16AD0,0x16AED,1},
    {0x16AF0,0x16AF4,2}, {0x16B00,0x16B2F,1}, {0x16B30,0x16B36,2}, {0x16B40,0x16B43,1},
    {0x16B50,0x16B59,3}, {0x16B5B,0x16B61,3}, {0x16B63,0x16B77,1}, {0x16B7D,0x16B8F,1},
    {0x16E40,0x16E7F,1}, {0x16E80,0x16E96,3}, {0x16F00,0x16F4A,1}, {0x16F4F,0x16F4F,2},
    {0x16F50,0x16F50,1}, {0x16F51,0x16F87,2}, {0x16F8F,0x16F92,2}, {0x16F93,0x16F9F,1},
    {0x16FE0,0x16FE1,1}, {0x16FE3,0x16FE3,1}, {0x16FE4,0x16FE4,2}, {0x16FF0,0x16FF1,2},
    {0x17000,0x187F7,1}, {0x18800,0x18CD5,1}, {0x18D00,0x18D08,1}, {0x1B000,0x1B11E,1},
    {0x1B150,0x1B152,1}, {0x1B164,0x1B167,1}, {0x1B170,0x1B2FB,1}, {0x1BC00,0x1BC6A,1},
    {0x1BC70,0x1BC7C,1}, {0x1BC80,0x1BC88,1}, {0x1BC90,0x1BC99,1}, {0x1BC9D,0x1BC9E,2},
    {0x1D165,0x1D169,2}, {0x1D16D,0x1D172,2}, {0x1D17B,0x1D182,2}, {0x1D185,0x1D18B,2},
    {0x1D1AA,0x1D1AD,2}, {0x1D242,0x1D244,2}, {0x1D2E0,0x1D2F3,3}, {0x1D360,0x1D378,3},
    {0x1D400,0x1D454,1}, {0x1D456,0x1D49C,1}, {0x1D49E,0x1D49F,1}, {0x1D4A2,0x1D4A2,1},
    {0x1D4A5,0x1D4A6,1}, {0x1D4A9,0x1D4AC,1}, {0x1D4AE,0x1D4B9,1}, {0x1D4BB,0x1D4BB,1},
    {0x1D4BD,0x1D4C3,1}, {0x1D4C5,0x1D505,1}, {0x1D507,0x1D50A,1}, {0x1D50D,0x1D514,1},
    {0x1D516,0x1D51C,1}, {0x1D51E,0x1D539,1}, {0x1D53B,0x1D53E,1}, {0x1D540,0x1D544,1},
    {0x1D546,0x1D546,1}, {0x1D54A,0x1D550,1}, {0x1D552,0x1D6A5,1}, {0x1D6A8,0x1D6C0,1},
    {0x1D6C2,0x1D6DA,1}, {0x1D6DC,0x1D6FA,1}, {0x1D6FC,0x1D714,1}, {0x1D716,0x1D734,1},
    {0x1D736,0x1D74E,1}, {0x1D750,0x1D76E,1}, {0x1D770,0x1D788,1}, {0x1D78A,0x1D7A8,1},
    {0x1D7AA,0x1D7C2,1}, {0x1D7C4,0x1D7CB,1}, {0x1D7CE,0x1D7FF,3}, {0x1DA00,0x1DA36,2},
    {0x1DA3B,0x1DA6C,2}, {0x1DA75,0x1DA75,2}, {0x1DA84,0x1DA84,2}, {0x1DA9B,0x1DA9F,2},
    {0x1DAA1,0x1DAAF,2}, {0x1E000,0x1E006,2}, {0x1E008,0x1E018,2}, {0x1E01B,0x1E021,2},
    {0x1E023,0x1E024,2}, {0x1E026,0x1E02A,2}, {0x1E100,0x1E12C,1}, {0x1E130,0x1E136,2},
    {0x1E137,0x1E13D,1}, {0x1E140,0x1E149,3}, {0x1E14E,0x1E14E,1}, {0x1E2C0,0x1E2EB,1},
    {0x1E2EC,0x1E2EF,2}, {0x1E2F0,0x1E2F9,3}, {0x1E800,0x1E8C4,1}, {0x1E8C7,0x1E8CF,3},
    {0x1E8D0,0x1E8D6,2}, {0x1E900,0x1E943,1}, {0x1E944,0x1E94A,2}, {0x1E94B,0x1E94B,1},
    {0x1E950,0x1E959,3}, {0x1EC71,0x1ECAB,3}, {0x1ECAD,0x1ECAF,3}, {0x1ECB1,0x1ECB4,3},
    {0x1ED01,0x1ED2D,3}, {0x1ED2F,0x1ED3D,3}, {0x1EE00,0x1EE03,1}, {0x1EE05,0x1EE1F,1},
    {0x1EE21,0x1EE22,1}, {0x1EE24,0x1EE24,1}, {0x1EE27,0x1EE27,1}, {0x1EE29,0x1EE32,1},
    {0x1EE34,0x1EE37,1}, {0x1EE39,0x1EE39,1}, {0x1EE3B,0x1EE3B,1}, {0x1EE42,0x1EE42,1},
    {0x1EE47,0x1EE47,1}, {0x1EE49,0x1EE49,1}, {0x1EE4B,0x1EE4B,1}, {0x1EE4D,0x1EE4F,1},
    {0x1EE51,0x1EE52,1}, {0x1EE54,0x1EE54,1}, {0x1EE57,0x1EE57,1}, {0x1EE59,0x1EE59,1},
    {0x1EE5B,0x1EE5B,1}, {0x1EE5D,0x1EE5D,1}, {0x1EE5F,0x1EE5F,1}, {0x1EE61,0x1EE62,1},
    {0x1EE64,0x1EE64,1}, {0x1EE67,0x1EE6A,1}, {0x1EE6C,0x1EE72,1}, {0x1EE74,0x1EE77,1},
    {0x1EE79,0x1EE7C,1}, {0x1EE7E,0x1EE7E,1}, {0x1EE80,0x1EE89,1}, {0x1EE8B,0x1EE9B,1},
    {0x1EEA1,0x1EEA3,1}, {0x1EEA5,0x1EEA9,1}, {0x1EEAB,0x1EEBB,1}, {0x1F100,0x1F10C,3},
    {0x1FBF0,0x1FBF9,3}, {0x20000,0x2A6DD,1}, {0x2A700,0x2B734,1}, {0x2B740,0x2B81D,1},
    {0x2B820,0x2CEA1,1}, {0x2CEB0,0x2EBE0,1}, {0x2F800,0x2FA1D,1}, {0x30000,0x3134A,1},
    {0xE0100,0xE01EF,2},
};
constexpr size_t kNumUniRanges = sizeof(kUniRanges) / sizeof(kUniRanges[0]);

constexpr uint32_t kOutOfRange = 0xFFFFFFFFu;

struct ByteMap {
    uint32_t b2u[256];
    int16_t u2b[324];  // GPT-2 mapping only uses code points < 324
    ByteMap() {
        for (int16_t& v : u2b) v = -1;
        uint32_t n = 0;
        for (uint32_t b = 0; b < 256; ++b) {
            const bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
            b2u[b] = keep ? b : 256 + n++;
            u2b[b2u[b]] = static_cast<int16_t>(b);
        }
    }
};

const ByteMap& byte_map() {
    static const ByteMap m;
    return m;
}

}  // namespace

// ---------------------------------------------------------------------------
// Unicode helpers
// ---------------------------------------------------------------------------
int unicode_class(uint32_t cp) {
    size_t lo = 0, hi = kNumUniRanges;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (kUniRanges[mid].hi < cp) {
            lo = mid + 1;
        } else if (kUniRanges[mid].lo > cp) {
            hi = mid;
        } else {
            return kUniRanges[mid].cls;
        }
    }
    return 0;
}

bool unicode_is_whitespace(uint32_t cp) {
    // Unicode White_Space property.
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F ||
           cp == 0x3000;
}

namespace {

// UTF-8 lead byte analysis: total sequence length and the valid range of the
// first continuation byte (rejects overlongs, surrogates and > U+10FFFF).
bool utf8_lead(uint8_t c0, size_t* need, uint32_t* cp, uint8_t* lo, uint8_t* hi) {
    *lo = 0x80;
    *hi = 0xBF;
    if (c0 < 0x80) {
        *need = 1;
        *cp = c0;
    } else if (c0 >= 0xC2 && c0 <= 0xDF) {
        *need = 2;
        *cp = c0 & 0x1Fu;
    } else if (c0 >= 0xE0 && c0 <= 0xEF) {
        *need = 3;
        *cp = c0 & 0x0Fu;
        if (c0 == 0xE0) *lo = 0xA0;
        if (c0 == 0xED) *hi = 0x9F;
    } else if (c0 >= 0xF0 && c0 <= 0xF4) {
        *need = 4;
        *cp = c0 & 0x07u;
        if (c0 == 0xF0) *lo = 0x90;
        if (c0 == 0xF4) *hi = 0x8F;
    } else {
        return false;
    }
    return true;
}

}  // namespace

uint32_t utf8_decode_one(std::string_view s, size_t i, size_t* len) {
    *len = 1;
    size_t need = 0;
    uint32_t cp = 0;
    uint8_t lo = 0, hi = 0;
    if (!utf8_lead(static_cast<uint8_t>(s[i]), &need, &cp, &lo, &hi)) return 0xFFFD;
    if (need == 1) return cp;
    if (need - 1 > s.size() - i - 1) return 0xFFFD;  // truncated
    for (size_t k = 1; k < need; ++k) {
        const auto ck = static_cast<uint8_t>(s[i + k]);
        const uint8_t klo = (k == 1) ? lo : 0x80, khi = (k == 1) ? hi : 0xBF;
        if (ck < klo || ck > khi) return 0xFFFD;
        cp = (cp << 6) | (ck & 0x3Fu);
    }
    *len = need;
    return cp;
}

void utf8_append(std::string* out, uint32_t cp) {
    if (cp < 0x80) {
        out->push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out->push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out->push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out->push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

size_t utf8_complete_prefix_len(std::string_view s) {
    const size_t n = s.size();
    // Find the last lead byte within the final 3 bytes; hold it back only if it
    // starts a valid but incomplete sequence.
    for (size_t back = 1; back <= 3 && back <= n; ++back) {
        const size_t start = n - back;
        const auto c0 = static_cast<uint8_t>(s[start]);
        if ((c0 & 0xC0) == 0x80) continue;
        size_t need = 0;
        uint32_t cp = 0;
        uint8_t lo = 0, hi = 0;
        if (!utf8_lead(c0, &need, &cp, &lo, &hi) || need <= back) return n;
        for (size_t k = 1; k < back; ++k) {
            const auto ck = static_cast<uint8_t>(s[start + k]);
            const uint8_t klo = (k == 1) ? lo : 0x80, khi = (k == 1) ? hi : 0xBF;
            if (ck < klo || ck > khi) return n;  // invalid: nothing to wait for
        }
        return start;
    }
    return n;
}

uint32_t byte_to_unicode(uint8_t b) { return byte_map().b2u[b]; }

int unicode_to_byte(uint32_t cp) { return cp < 324 ? byte_map().u2b[cp] : -1; }

// ---------------------------------------------------------------------------
// Pre-tokenizer (hand-coded Qwen2 / Qwen3.5 regex; mirrors llama.cpp's
// custom llama3-style splitter with \p{N} single digits)
// ---------------------------------------------------------------------------
std::vector<std::pair<size_t, size_t>> pretokenize(std::string_view text, PreTokenizer kind) {
    std::vector<uint32_t> cps;
    std::vector<size_t> offs;
    cps.reserve(text.size());
    offs.reserve(text.size() + 1);
    for (size_t i = 0; i < text.size();) {
        size_t len = 1;
        cps.push_back(utf8_decode_one(text, i, &len));
        offs.push_back(i);
        i += len;
    }
    offs.push_back(text.size());
    const size_t n = cps.size();
    const bool lm = kind == PreTokenizer::Qwen35;

    auto cpt = [&](size_t p) { return p < n ? cps[p] : kOutOfRange; };
    auto in_range = [&](size_t p) { return p < n; };
    auto cls = [&](size_t p) { return p < n ? unicode_class(cps[p]) : -1; };
    auto is_letter = [&](size_t p) { return cls(p) == 1; };
    auto is_run = [&](size_t p) {  // letter-run member: \p{L} (Qwen2) or [\p{L}\p{M}] (Qwen3.5)
        const int c = cls(p);
        return c == 1 || (lm && c == 2);
    };
    auto is_number = [&](size_t p) { return cls(p) == 3; };
    auto is_ws = [&](size_t p) { return p < n && unicode_is_whitespace(cps[p]); };
    // Excluded set of the punctuation run: \s \p{L} \p{N} (+ \p{M} for Qwen3.5).
    auto is_excl = [&](size_t p) { return is_ws(p) || is_letter(p) || is_number(p) || (lm && cls(p) == 2); };
    auto lower = [](uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; };

    std::vector<std::pair<size_t, size_t>> out;
    size_t pos = 0, start = 0;
    auto add = [&](size_t end_cp) {
        if (end_cp > start) out.emplace_back(offs[start], offs[end_cp]);
        start = end_cp;
        pos = end_cp;
    };
    while (pos < n) {
        const uint32_t c = cpt(pos);
        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (c == '\'' && pos + 1 < n) {
            const uint32_t c1 = lower(cpt(pos + 1));
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                add(pos + 2);
                continue;
            }
            if (pos + 2 < n) {
                const uint32_t c2 = lower(cpt(pos + 2));
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    add(pos + 3);
                    continue;
                }
            }
        }
        // [^\r\n\p{L}\p{N}]?\p{L}+   (Qwen3.5: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+)
        if (!(c == '\r' || c == '\n' || is_number(pos))) {
            if (is_run(pos) || is_run(pos + 1)) {
                size_t p = pos + 1;
                while (is_run(p)) ++p;
                add(p);
                continue;
            }
        }
        // \p{N}
        if (is_number(pos)) {
            add(pos + 1);
            continue;
        }
        // <space>?[^\s\p{L}\p{N}]+[\r\n]*
        {
            const size_t q = (c == ' ') ? pos + 1 : pos;
            if (in_range(q) && !is_excl(q)) {
                size_t p = q;
                while (in_range(p) && !is_excl(p)) ++p;
                while (cpt(p) == '\r' || cpt(p) == '\n') ++p;
                add(p);
                continue;
            }
        }
        size_t num_ws = 0, last_rn_end = 0;
        while (is_ws(pos + num_ws)) {
            const uint32_t c2 = cpt(pos + num_ws);
            if (c2 == '\r' || c2 == '\n') last_rn_end = pos + num_ws + 1;
            ++num_ws;
        }
        // \s*[\r\n]+
        if (last_rn_end > 0) {
            add(last_rn_end);
            continue;
        }
        // \s+(?!\S)
        if (num_ws > 1 && in_range(pos + num_ws)) {
            add(pos + num_ws - 1);
            continue;
        }
        // \s+
        if (num_ws > 0) {
            add(pos + num_ws);
            continue;
        }
        // no match: single code point
        add(pos + 1);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------
struct Tokenizer::TrieNode {
    struct Node {
        std::vector<std::pair<uint8_t, uint32_t>> next;  // sorted by byte
        int32_t id = -1;
    };
    std::vector<Node> nodes{Node()};

    void insert(std::string_view s, int32_t id) {
        uint32_t cur = 0;
        for (char ch : s) {
            const auto b = static_cast<uint8_t>(ch);
            auto& nx = nodes[cur].next;
            auto it = std::lower_bound(nx.begin(), nx.end(), b,
                                       [](const std::pair<uint8_t, uint32_t>& e, uint8_t v) { return e.first < v; });
            if (it != nx.end() && it->first == b) {
                cur = it->second;
            } else {
                const auto idx = static_cast<uint32_t>(nodes.size());
                nx.insert(it, {b, idx});
                nodes.emplace_back();
                cur = idx;
            }
        }
        if (nodes[cur].id < 0) nodes[cur].id = id;  // first (lowest) id wins on duplicates
    }

    // Longest special token starting at text[i]; returns its byte length (0 if none).
    size_t longest(std::string_view text, size_t i, int32_t* id) const {
        uint32_t cur = 0;
        size_t best = 0;
        for (size_t k = i; k < text.size(); ++k) {
            const auto b = static_cast<uint8_t>(text[k]);
            const auto& nx = nodes[cur].next;
            auto it = std::lower_bound(nx.begin(), nx.end(), b,
                                       [](const std::pair<uint8_t, uint32_t>& e, uint8_t v) { return e.first < v; });
            if (it == nx.end() || it->first != b) break;
            cur = it->second;
            if (nodes[cur].id >= 0) {
                best = k - i + 1;
                *id = nodes[cur].id;
            }
        }
        return best;
    }
};

Tokenizer::Tokenizer() = default;
Tokenizer::~Tokenizer() = default;

TokenType Tokenizer::token_type(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= types_.size()) return TokenType::UNDEFINED;
    return types_[static_cast<size_t>(id)];
}

int32_t Tokenizer::token_id(std::string_view text) const {
    auto it = token_to_id_.find(std::string(text));
    return it == token_to_id_.end() ? -1 : it->second;
}

bool Tokenizer::load(const GGUFModel& m, std::string* err) {
    tokens_.clear();
    types_.clear();
    pieces_.clear();
    piece_ok_.clear();
    token_to_id_.clear();
    merge_rank_.clear();
    n_merges_ = n_special_ = 0;
    bos_id_ = eos_id_ = -1;
    special_trie_ = std::make_unique<TrieNode>();

    std::string model_name;
    if (!m.get_str("tokenizer.ggml.model", &model_name, true, nullptr, err)) return false;
    if (model_name != "gpt2") {
        set_err(err, "tokenizer: unsupported tokenizer.ggml.model '" + model_name + "' (expected gpt2 byte-level BPE)");
        return false;
    }
    if (!m.get_str("tokenizer.ggml.pre", &pre_name_, true, nullptr, err)) return false;
    if (pre_name_ == "qwen2") {
        pre_ = PreTokenizer::Qwen2;
    } else if (pre_name_ == "qwen35" || pre_name_ == "qwen4" || pre_name_ == "qwen4exp") {
        pre_ = PreTokenizer::Qwen35;
    } else {
        set_err(err, "tokenizer: unsupported tokenizer.ggml.pre '" + pre_name_ + "'");
        return false;
    }

    const std::vector<std::string>* toks = nullptr;
    if (!m.get_str_array("tokenizer.ggml.tokens", &toks, true, nullptr, err)) return false;
    if (toks->empty() || toks->size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        set_err(err, "tokenizer: invalid vocabulary size");
        return false;
    }
    std::vector<int64_t> types;
    if (!m.get_i64_array("tokenizer.ggml.token_type", &types, true, nullptr, err)) return false;
    if (types.size() != toks->size()) {
        set_err(err, "tokenizer: token_type length " + std::to_string(types.size()) + " != tokens length " +
                         std::to_string(toks->size()));
        return false;
    }
    tokens_ = *toks;
    types_.resize(tokens_.size());
    pieces_.resize(tokens_.size());
    piece_ok_.assign(tokens_.size(), 1);
    token_to_id_.reserve(tokens_.size());
    for (size_t i = 0; i < tokens_.size(); ++i) {
        const int64_t t = types[i];
        if (t < 0 || t > 6) {
            set_err(err, "tokenizer: invalid token type " + std::to_string(t) + " for token " + std::to_string(i));
            return false;
        }
        types_[i] = static_cast<TokenType>(t);
        const auto id = static_cast<int32_t>(i);
        token_to_id_.emplace(tokens_[i], id);  // first id wins on duplicate texts
        const std::string& s = tokens_[i];
        switch (types_[i]) {
            case TokenType::CONTROL:
            case TokenType::USER_DEFINED:
                pieces_[i] = s;
                if (!s.empty()) {
                    special_trie_->insert(s, id);
                    ++n_special_;
                }
                break;
            case TokenType::BYTE: {
                unsigned v = 0;
                if (s.size() == 6 && s.compare(0, 3, "<0x") == 0 && s[5] == '>' &&
                    std::sscanf(s.c_str() + 3, "%2x", &v) == 1) {
                    pieces_[i] = std::string(1, static_cast<char>(v));
                } else {
                    piece_ok_[i] = 0;
                }
                break;
            }
            case TokenType::NORMAL:
            case TokenType::UNDEFINED: {
                std::string raw;
                for (size_t k = 0; k < s.size();) {
                    size_t len = 1;
                    const uint32_t cp = utf8_decode_one(s, k, &len);
                    const int b = unicode_to_byte(cp);
                    if (b < 0) {
                        piece_ok_[i] = 0;
                        break;
                    }
                    raw.push_back(static_cast<char>(b));
                    k += len;
                }
                if (piece_ok_[i]) pieces_[i] = std::move(raw);
                break;
            }
            case TokenType::UNKNOWN:
            case TokenType::UNUSED: break;  // render as nothing
        }
    }

    const std::vector<std::string>* merges = nullptr;
    if (!m.get_str_array("tokenizer.ggml.merges", &merges, true, nullptr, err)) return false;
    merge_rank_.reserve(merges->size());
    for (size_t r = 0; r < merges->size(); ++r) {
        const std::string& mg = (*merges)[r];
        const size_t sp = mg.find(' ', 1);
        if (sp == std::string::npos || sp + 1 >= mg.size()) {
            set_err(err, "tokenizer: malformed merge #" + std::to_string(r) + " '" + mg + "'");
            return false;
        }
        merge_rank_.emplace(mg, static_cast<int32_t>(std::min<size_t>(r, std::numeric_limits<int32_t>::max())));
    }
    n_merges_ = merges->size();

    auto load_id = [&](const char* key, int32_t* out) {
        int64_t v = -1;
        bool present = false;
        if (!m.get_i64(key, &v, false, &present, err)) return false;
        if (!present) return true;
        if (v < 0 || static_cast<uint64_t>(v) >= tokens_.size()) {
            set_err(err, std::string("tokenizer: ") + key + " " + std::to_string(v) + " out of vocabulary range");
            return false;
        }
        *out = static_cast<int32_t>(v);
        return true;
    };
    if (!load_id("tokenizer.ggml.bos_token_id", &bos_id_)) return false;
    if (!load_id("tokenizer.ggml.eos_token_id", &eos_id_)) return false;

    // Byte-level BPE must be able to encode every byte.
    for (uint32_t b = 0; b < 256; ++b) {
        std::string s;
        utf8_append(&s, byte_to_unicode(static_cast<uint8_t>(b)));
        if (!token_to_id_.count(s)) {
            set_err(err, "tokenizer: vocabulary lacks the byte-level token for byte " + std::to_string(b));
            return false;
        }
    }
    return true;
}

bool Tokenizer::bpe_word(std::string_view word, std::vector<int32_t>* out, std::string* err) const {
    // Map raw bytes to byte-level unicode; each byte is one initial symbol.
    std::string mapped;
    mapped.reserve(word.size() * 2);
    struct Sym {
        int32_t prev, next;
        uint32_t off, len;
    };
    std::vector<Sym> syms;
    syms.reserve(word.size());
    for (size_t i = 0; i < word.size(); ++i) {
        const auto off = static_cast<uint32_t>(mapped.size());
        utf8_append(&mapped, byte_to_unicode(static_cast<uint8_t>(word[i])));
        syms.push_back({static_cast<int32_t>(i) - 1, static_cast<int32_t>(i) + 1, off,
                        static_cast<uint32_t>(mapped.size()) - off});
    }
    if (syms.empty()) return true;
    syms.back().next = -1;

    struct Bigram {
        int32_t left, right;
        int32_t rank;
        uint32_t len;  // combined byte length at push time (staleness check)
    };
    auto cmp = [](const Bigram& a, const Bigram& b) {
        return a.rank > b.rank || (a.rank == b.rank && a.left > b.left);
    };
    std::priority_queue<Bigram, std::vector<Bigram>, decltype(cmp)> pq(cmp);
    std::string key;
    auto sym_text = [&](int32_t i) { return std::string_view(mapped).substr(syms[i].off, syms[i].len); };
    auto try_add = [&](int32_t l, int32_t r) {
        if (l < 0 || r < 0) return;
        const std::string_view a = sym_text(l), b = sym_text(r);
        key.assign(a);
        key.push_back(' ');
        key.append(b);
        auto it = merge_rank_.find(key);
        if (it == merge_rank_.end()) return;
        pq.push({l, r, it->second, syms[l].len + syms[r].len});
    };
    for (int32_t i = 0; i + 1 < static_cast<int32_t>(syms.size()); ++i) try_add(i, i + 1);

    while (!pq.empty()) {
        const Bigram bg = pq.top();
        pq.pop();
        Sym& l = syms[bg.left];
        Sym& r = syms[bg.right];
        // Stale if either side was merged away / changed since the push.
        if (l.len == 0 || r.len == 0 || l.next != bg.right || l.len + r.len != bg.len) continue;
        l.len += r.len;
        r.len = 0;
        l.next = r.next;
        if (r.next >= 0) syms[r.next].prev = bg.left;
        try_add(l.prev, bg.left);
        try_add(bg.left, l.next);
    }

    for (int32_t i = 0; i >= 0; i = syms[i].next) {
        const std::string_view t = sym_text(i);
        auto it = token_to_id_.find(std::string(t));
        if (it != token_to_id_.end()) {
            out->push_back(it->second);
            continue;
        }
        // Fallback: one token per byte-level character (always present; checked at load).
        for (size_t k = 0; k < t.size();) {
            size_t len = 1;
            (void)utf8_decode_one(t, k, &len);
            auto jt = token_to_id_.find(std::string(t.substr(k, len)));
            if (jt == token_to_id_.end()) {
                set_err(err, "tokenizer: no token for byte-level symbol");
                return false;
            }
            out->push_back(jt->second);
            k += len;
        }
    }
    return true;
}

bool Tokenizer::encode(std::string_view text, std::vector<int32_t>* out, std::string* err, bool parse_special) const {
    out->clear();
    if (tokens_.empty()) {
        set_err(err, "tokenizer: not loaded");
        return false;
    }
    auto flush = [&](size_t b, size_t e) {
        if (e <= b) return true;
        const std::string_view seg = text.substr(b, e - b);
        for (const auto& [wb, we] : pretokenize(seg, pre_)) {
            if (!bpe_word(seg.substr(wb, we - wb), out, err)) return false;
        }
        return true;
    };
    size_t seg_start = 0, i = 0;
    while (i < text.size()) {
        if (parse_special) {
            int32_t id = -1;
            const size_t len = special_trie_->longest(text, i, &id);
            if (len > 0) {
                if (!flush(seg_start, i)) return false;
                out->push_back(id);
                i += len;
                seg_start = i;
                continue;
            }
        }
        ++i;
    }
    return flush(seg_start, text.size());
}

bool Tokenizer::decode_piece(int32_t id, std::string* out, std::string* err) const {
    if (id < 0 || static_cast<size_t>(id) >= tokens_.size()) {
        set_err(err, "tokenizer: token id " + std::to_string(id) + " out of range");
        return false;
    }
    if (!piece_ok_[static_cast<size_t>(id)]) {
        set_err(err, "tokenizer: token " + std::to_string(id) + " is not byte-level decodable");
        return false;
    }
    *out = pieces_[static_cast<size_t>(id)];
    return true;
}

bool Tokenizer::decode(std::span<const int32_t> ids, std::string* out, std::string* err) const {
    out->clear();
    std::string piece;
    for (int32_t id : ids) {
        if (!decode_piece(id, &piece, err)) return false;
        out->append(piece);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Chat template
// ---------------------------------------------------------------------------
namespace {
constexpr std::string_view kToolCallOpen = "<tool_call>";
constexpr std::string_view kToolCallClose = "</tool_call>";

bool is_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

std::string_view trim_space(std::string_view s) {
    while (!s.empty() && is_space(s.front())) s.remove_prefix(1);
    while (!s.empty() && is_space(s.back())) s.remove_suffix(1);
    return s;
}

// A Qwen XML parameter VALUE: JSON objects / arrays / numbers / true /
// false / null keep their JSON type; anything else is a string.
json::Value xml_param_value(const std::string& v) {
    json::Value parsed;
    if (json::parse(v, &parsed, nullptr) && !parsed.is_string()) return parsed;
    return json::Value(v);
}

// <function=NAME> <parameter=KEY>VALUE</parameter> ... </function>
bool parse_xml_call(std::string_view t, ToolCall* tc) {
    constexpr std::string_view kFn = "<function=", kFnEnd = "</function>", kParam = "<parameter=",
                               kParamEnd = "</parameter>";
    if (t.substr(0, kFn.size()) != kFn || t.size() < kFn.size() + kFnEnd.size() ||
        t.substr(t.size() - kFnEnd.size()) != kFnEnd) {
        return false;
    }
    const size_t gt = t.find('>');
    if (gt == std::string_view::npos || gt + 1 > t.size() - kFnEnd.size()) return false;
    const std::string_view name = t.substr(kFn.size(), gt - kFn.size());
    if (name.empty() || name.find_first_of(" \t\r\n<\"") != std::string_view::npos) return false;
    std::string_view rest = t.substr(gt + 1, t.size() - kFnEnd.size() - gt - 1);
    json::Value args = json::Value::object();
    while (true) {
        rest = trim_space(rest);
        if (rest.empty()) break;
        if (rest.substr(0, kParam.size()) != kParam) return false;
        const size_t kgt = rest.find('>');
        if (kgt == std::string_view::npos) return false;
        const std::string_view key = rest.substr(kParam.size(), kgt - kParam.size());
        if (key.empty() || key.find_first_of("\r\n<") != std::string_view::npos || args.find(key)) return false;
        const size_t vend = rest.find(kParamEnd, kgt + 1);
        if (vend == std::string_view::npos) return false;
        std::string_view value = rest.substr(kgt + 1, vend - kgt - 1);
        if (value.find(kParam) != std::string_view::npos) return false;  // unterminated earlier parameter
        if (value.starts_with("\r\n")) value.remove_prefix(2);
        else if (value.starts_with('\n')) value.remove_prefix(1);
        if (value.ends_with("\r\n")) value.remove_suffix(2);
        else if (value.ends_with('\n')) value.remove_suffix(1);
        args.set(key, xml_param_value(std::string(value)));
        rest = rest.substr(vend + kParamEnd.size());
    }
    tc->name = std::string(name);
    tc->arguments = json::serialize(args);
    return true;
}

// The text between <tool_call> and </tool_call>.
bool parse_tool_call_block(std::string_view inner, ToolCall* tc) {
    std::string_view t = trim_space(inner);
    if (!t.empty() && t.front() == '{') {
        // Real Qwen4 weights occasionally emit stray Qwen XML closing tags
        // (</parameter> / </function>) after a complete JSON tool-call object.
        while (true) {
            t = trim_space(t);
            if (t.size() >= 11 && t.substr(t.size() - 11) == "</function>") {
                t.remove_suffix(11);
            } else if (t.size() >= 12 && t.substr(t.size() - 12) == "</parameter>") {
                t.remove_suffix(12);
            } else {
                break;
            }
        }
        json::Value v;
        if (!json::parse(t, &v, nullptr) || !v.is_object()) return false;
        const json::Value* name = v.find("name");
        if (!name || !name->is_string() || name->as_string().empty()) return false;
        const json::Value* a = v.find("arguments");
        if (!a || a->is_null()) {
            tc->arguments = "{}";
        } else if (a->is_object()) {
            tc->arguments = json::serialize(*a);
        } else if (a->is_string()) {
            json::Value inner_args;
            if (!json::parse(a->as_string(), &inner_args, nullptr) || !inner_args.is_object()) return false;
            tc->arguments = a->as_string();
        } else {
            return false;
        }
        tc->name = name->as_string();
        return true;
    }
    return parse_xml_call(t, tc);
}

}  // namespace

std::string trim_blank_lines(std::string_view s) {
    size_t i = 0, line_start = 0;
    while (i < s.size() && is_space(s[i])) {
        if (s[i] == '\n') line_start = i + 1;
        ++i;
    }
    if (i == s.size()) return std::string();
    s.remove_prefix(line_start);
    while (!s.empty() && is_space(s.back())) s.remove_suffix(1);
    return std::string(s);
}

std::string extract_tool_calls(std::string_view body, std::vector<ToolCall>* calls) {
    std::string rest;
    size_t pos = 0;
    while (pos < body.size()) {
        size_t a = body.find(kToolCallOpen, pos);
        if (a == std::string_view::npos) break;
        const size_t b = body.find(kToolCallClose, a + kToolCallOpen.size());
        if (b == std::string_view::npos) break;  // unterminated: stays verbatim
        // A stray opener before the real one stays as text.
        const size_t last_open = body.rfind(kToolCallOpen, b);
        if (last_open != std::string_view::npos && last_open > a) a = last_open;
        const size_t end = b + kToolCallClose.size();
        ToolCall tc;
        if (parse_tool_call_block(body.substr(a + kToolCallOpen.size(), b - a - kToolCallOpen.size()), &tc)) {
            rest.append(body.substr(pos, a - pos));
            calls->push_back(std::move(tc));
        } else {
            rest.append(body.substr(pos, end - pos));  // malformed: kept verbatim
        }
        pos = end;
    }
    if (pos < body.size()) rest.append(body.substr(pos));
    return rest;
}

ParsedAssistantOutput parse_assistant_output(std::string_view raw, bool started_inside_think) {
    ParsedAssistantOutput p;
    std::string_view s = raw;
    bool inside = started_inside_think;
    if (!inside) {
        size_t k = 0;
        while (k < s.size() && is_space(s[k])) ++k;
        if (s.substr(k, 7) == "<think>") {
            s.remove_prefix(k + 7);
            inside = true;
        }
    }
    auto trim_reasoning = [](std::string_view r) {
        while (!r.empty() && r.front() == '\n') r.remove_prefix(1);
        while (!r.empty() && is_space(r.back())) r.remove_suffix(1);
        return std::string(r);
    };
    if (inside) {
        const size_t e = s.find("</think>");
        if (e == std::string_view::npos) {
            p.reasoning = trim_reasoning(s);
            p.reasoning_open = true;
            return p;
        }
        p.reasoning = trim_reasoning(s.substr(0, e));
        s.remove_prefix(e + 8);
        while (!s.empty() && s.front() == '\n') s.remove_prefix(1);
    }
    p.body = std::string(s);
    p.content = trim_blank_lines(extract_tool_calls(s, &p.tool_calls));
    return p;
}

std::string_view reasoning_effort_name(ReasoningEffort e) {
    switch (e) {
        case ReasoningEffort::Off: return "off";
        case ReasoningEffort::Low: return "low";
        case ReasoningEffort::High: return "high";
        case ReasoningEffort::XHigh: return "xhigh";
        case ReasoningEffort::Unspecified: return {};
    }
    return {};
}

bool parse_reasoning_effort(std::string_view s, ReasoningEffort* out) {
    for (auto e : {ReasoningEffort::Off, ReasoningEffort::Low, ReasoningEffort::High, ReasoningEffort::XHigh}) {
        if (s == reasoning_effort_name(e)) {
            *out = e;
            return true;
        }
    }
    return false;
}

bool resolve_reasoning_effort(std::optional<bool> enabled, ReasoningEffort effort,
                              ReasoningEffort* effective, std::string* err) {
    if (effort == ReasoningEffort::Unspecified) {
        effort = enabled.value_or(true) ? ReasoningEffort::High : ReasoningEffort::Off;
    } else if (reasoning_effort_name(effort).empty()) {
        set_err(err, "unsupported reasoning effort");
        return false;
    }
    if (enabled && *enabled != (effort != ReasoningEffort::Off)) {
        set_err(err, "conflict thinking settings: enable_thinking and reasoning_effort disagree");
        return false;
    }
    *effective = effort;
    return true;
}

namespace {

// Python str.strip includes four additional ASCII separators.
std::string_view strip(std::string_view s, bool left = true, bool right = true) {
    size_t first = s.size(), end = 0;
    for (size_t i = 0, len = 0; i < s.size(); i += len) {
        const auto cp = utf8_decode_one(s, i, &len);
        if (!unicode_is_whitespace(cp) && !(cp >= 0x1c && cp <= 0x1f)) {
            first = std::min(i, first);
            end = i + len;
        }
    }
    if (!end) return {};
    return s.substr(left ? first : 0, (right ? end : s.size()) - (left ? first : 0));
}

// json.dumps(ensure_ascii=False) uses insertion order, spaced separators,
// exact integers and shortest floats with fixed notation for exponents -4..15.
void append_json(const json::Value& v, std::string& out) {
    if (v.is_array() || v.is_object()) {
        out += v.is_array() ? '[' : '{';
        size_t n = 0;
        if (v.is_object()) {
            for (const auto& [key, value] : v.as_object()) {
                if (n++) out += ", ";
                json::escape_string(key, &out);
                out += ": ";
                append_json(value, out);
            }
        } else {
            for (const auto& value : v.as_array()) {
                if (n++) out += ", ";
                append_json(value, out);
            }
        }
        out += v.is_array() ? ']' : '}';
    } else if (v.is_number() && v.lexeme().find_first_of(".eE") != std::string::npos) {
        char buf[64];
        auto end = std::to_chars(buf, buf + sizeof(buf), v.as_number(), std::chars_format::scientific).ptr;
        const char* exp = std::find(buf, end, 'e');
        int power = 0;
        std::from_chars(exp + 2, end, power);
        if (exp[1] == '-') power = -power;
        if (power >= -4 && power < 16) {
            end = std::to_chars(buf, buf + sizeof(buf), v.as_number(), std::chars_format::fixed).ptr;
            out.append(buf, end);
            if (std::find(buf, end, '.') == end) out += ".0";
        } else {
            out.append(buf, end);
        }
    } else if (v.is_number() && v.lexeme() == "-0") {
        out += '0';
    } else {
        json::serialize_to(v, &out);
    }
}

using Segments = std::vector<EncodeSegment>;

bool render_tools(const std::vector<ToolDef>& tools, Segments& s, std::string* err) {
    s.push_back({"\n\n", true});
    s.push_back({"# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                 "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n", true});
    for (const auto& t : tools) {
        json::Value params;
        if (t.name.empty() || !json::parse(t.parameters_json.empty() ? "{}" : t.parameters_json, &params, nullptr) ||
            !params.is_object()) {
            set_err(err, "tool requires a non-empty name and JSON object parameters");
            return false;
        }
        auto fn = json::Value::object();
        fn.set("name", t.name);
        if (!t.description.empty()) fn.set("description", t.description);
        fn.set("parameters", params);
        auto tool = json::Value::object();
        tool.set("type", "function");
        tool.set("function", fn);
        s.emplace_back();
        append_json(tool, s.back().text);
        s.push_back({"\n", true});
    }
    s.push_back({"</tools>\n\nIf you choose to call a function, use exactly this format:\n", true});
    s.push_back({"<tool_call>\n", true});
    s.push_back({"<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
                 "</parameter>\n</function>\n", false});
    s.push_back({"</tool_call>", true});
    return true;
}

bool render_call(const ToolCall& tc, Segments& s, std::string* err) {
    auto args = json::Value::object();
    const auto text = strip(tc.arguments);
    if (tc.name.empty() || (!text.empty() && !json::parse(text, &args, nullptr)) ||
        (!args.is_object() && !args.is_array())) {
        set_err(err, "tool call requires a name and JSON object or array of objects as arguments");
        return false;
    }
    std::string body = "<function=" + tc.name + ">\n";
    auto parameters = [&](const json::Value& obj) {
        for (const auto& [key, v] : obj.as_object()) {
            body += "<parameter=" + key + ">\n";
            if (v.is_string()) body += v.as_string();
            else append_json(v, body);
            body += "\n</parameter>\n";
        }
    };
    if (args.is_object()) parameters(args);
    else {
        for (const auto& obj : args.as_array()) {
            if (!obj.is_object()) {
                set_err(err, "tool call argument array must contain only objects");
                return false;
            }
            parameters(obj);
        }
    }
    body += "</function>\n";
    s.push_back({"<tool_call>\n", true});
    s.push_back({std::move(body), false});
    s.push_back({"</tool_call>", true});
    return true;
}

void render_content(const ChatMessage& msg, Segments& s) {
    const size_t start = s.size();
    if (msg.content_parts.empty()) {
        if (!msg.content.empty()) s.push_back({msg.content, false});
    } else {
        for (const auto& part : msg.content_parts)
            if (!part.empty()) s.push_back({part, false});
    }
    if (msg.role != "assistant") return;
    // The reference retains text parts emptied by trimming.
    for (size_t i = start; i < s.size(); ++i) {
        s[i].text = strip(s[i].text, true, false);
        if (!s[i].text.empty()) break;
    }
    for (size_t i = s.size(); i > start; --i) {
        s[i - 1].text = strip(s[i - 1].text, false, true);
        if (!s[i - 1].text.empty()) break;
    }
}

void generation_prompt(ReasoningEffort effort, Segments& s) {
    s.push_back({"<|im_start|>assistant\n", true});
    s.push_back({"<think>", true});
    if (effort == ReasoningEffort::Off) s.push_back({"</think>", true});
}

}  // namespace

bool format_chat_segments(const std::vector<ChatMessage>& messages, const std::vector<ToolDef>& tools,
                          const ChatFormatOptions& opt, Segments* out, std::string* err) {
    ReasoningEffort effort;
    if (!resolve_reasoning_effort(opt.enable_thinking, opt.reasoning_effort, &effort, err)) return false;
    Segments s{{"<|im_start|>system\n", true},
               {"Reasoning effort is set to " + std::string(reasoning_effort_name(effort)) + ".", false}};
    if (!tools.empty() && !render_tools(tools, s, err)) return false;
    s.push_back({"<|im_end|>\n", true});

    size_t last_user = 0;
    std::vector<const ChatMessage*> order;
    std::unordered_map<std::string, size_t> positions;
    for (size_t i = 0; i < messages.size();) {
        const auto& m = messages[i];
        if (m.role == "assistant") {
            positions.clear();
            for (size_t j = 0; j < m.tool_calls.size(); ++j) {
                const auto& id = m.tool_calls[j].id;
                if (!id.empty()) positions.emplace(id, j);
            }
        }
        if (m.role == "user") last_user = i;
        if (m.role != "tool") {
            order.push_back(&m);
            ++i;
            continue;
        }
        const size_t begin = i;
        bool resolved = true;
        while (i < messages.size() && messages[i].role == "tool") {
            resolved &= positions.contains(messages[i].tool_call_id);
            order.push_back(&messages[i++]);
        }
        if (resolved) {
            std::stable_sort(order.begin() + begin, order.end(), [&](auto a, auto b) {
                return positions.at(a->tool_call_id) < positions.at(b->tool_call_id);
            });
        }
    }
    for (size_t i = 0; i < order.size(); ++i) {
        const auto& m = *order[i];
        if (m.role == "assistant") {
            s.push_back({"<|im_start|>assistant\n", true});
            s.push_back({"<think>", true});
            if (opt.preserve_thinking || i >= last_user) {
                const auto reasoning = strip(m.reasoning_content);
                if (!reasoning.empty()) s.push_back({std::string(reasoning), false});
            }
            s.push_back({"</think>", true});
            render_content(m, s);
            for (const auto& tc : m.tool_calls)
                if (!render_call(tc, s, err)) return false;
            s.push_back({"<|im_end|>", true});
            s.push_back({"\n", true});
        } else {
            if (!m.tool_calls.empty()) {
                set_err(err, "only assistant messages may carry tool_calls");
                return false;
            }
            if (m.role == "developer" || m.role == "system") s.push_back({"<|im_start|>system\n", true});
            else if (m.role == "user") s.push_back({"<|im_start|>user\n", true});
            else if (m.role == "tool") s.push_back({"<|im_start|>tool\n", true});
            else {
                set_err(err, "unsupported role '" + m.role + "'");
                return false;
            }
            render_content(m, s);
            s.push_back({m.role == "tool" ? "\n<|im_end|>\n" : "<|im_end|>\n", true});
        }
    }
    if (opt.add_generation_prompt) generation_prompt(effort, s);
    *out = std::move(s);
    return true;
}

bool format_chat_turn_continuation_segments(std::string_view message, ReasoningEffort effort,
                                            bool prepend_im_end, Segments* out, std::string* err) {
    if (!resolve_reasoning_effort({}, effort, &effort, err)) return false;
    out->clear();
    if (prepend_im_end) out->push_back({"<|im_end|>", true});
    out->push_back({"\n", true});
    out->push_back({"<|im_start|>user\n", true});
    out->push_back({std::string(message), false});
    out->push_back({"<|im_end|>\n", true});
    generation_prompt(effort, *out);
    return true;
}

bool encode_chat_segments(const Tokenizer& tok, const Segments& segs, std::vector<int32_t>* ids,
                          std::string* err, std::vector<size_t>* ends) {
    ids->clear();
    if (ends) ends->clear();
    std::vector<int32_t> part;
    for (const auto& seg : segs) {
        if (!tok.encode(seg.text, &part, err, seg.allow_special)) return false;
        ids->insert(ids->end(), part.begin(), part.end());
        if (ends) ends->push_back(ids->size());
    }
    return true;
}

bool format_chat_with_tools(const std::vector<ChatMessage>& messages, const std::vector<ToolDef>& tools,
                            bool enable_thinking, std::string* out, std::string* err, bool add_generation_prompt) {
    Segments s;
    ChatFormatOptions opt;
    opt.enable_thinking = enable_thinking;
    opt.add_generation_prompt = add_generation_prompt;
    if (!format_chat_segments(messages, tools, opt, &s, err)) return false;
    out->clear();
    for (const auto& seg : s) *out += seg.text;
    return true;
}

bool format_chat(const std::vector<ChatMessage>& messages, bool enable_thinking, std::string* out, std::string* err,
                 bool add_generation_prompt) {
    for (const auto& m : messages) {
        if (m.role == "tool") {
            set_err(err, "format_chat: unsupported role 'tool'");
            return false;
        }
    }
    return format_chat_with_tools(messages, {}, enable_thinking, out, err, add_generation_prompt);
}

}  // namespace q4m
