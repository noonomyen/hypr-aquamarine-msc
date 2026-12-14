// Check for the damage-cell merge of the muxless scanout copy path: the function that turns dirty
// grid cells into the copy rectangle list. It is pure logic, so it is checked here rather than on
// hardware - the one failure mode that has to be impossible is a rectangle that runs outside the
// frame, which faults the device instead of returning an error.
#include "ScanoutCopy.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using Aquamarine::SMSCDamageRect;

#define CHECK(cond)                                                                                                                                                                \
    do {                                                                                                                                                                           \
        if (!(cond)) {                                                                                                                                                             \
            std::fprintf(stderr, "ScanoutCopyDamage: FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond);                                                                              \
            std::exit(1);                                                                                                                                                          \
        }                                                                                                                                                                          \
    } while (0)

static bool covers(const std::vector<SMSCDamageRect>& rects, int32_t x, int32_t y) {
    for (const auto& R : rects) {
        if (x >= R.x && x < R.x + R.w && y >= R.y && y < R.y + R.h)
            return true;
    }
    return false;
}

static bool allInside(const std::vector<SMSCDamageRect>& rects, uint32_t w, uint32_t h) {
    for (const auto& R : rects) {
        if (R.w <= 0 || R.h <= 0 || R.x < 0 || R.y < 0 || R.x + R.w > (int32_t)w || R.y + R.h > (int32_t)h)
            return false;
    }
    return true;
}

static void checkCellsCovered(const std::vector<SMSCDamageRect>& cells, const std::vector<SMSCDamageRect>& merged) {
    for (const auto& C : cells) {
        CHECK(covers(merged, C.x, C.y));
        CHECK(covers(merged, C.x + C.w - 1, C.y + C.h - 1));
        CHECK(covers(merged, C.x + C.w / 2, C.y + C.h / 2));
    }
}

int main() {
    const uint32_t W = 2560, H = 1440, CAP = 16;

    CHECK(Aquamarine::mscMergeCells({}, CAP, W, H).empty());

    {
        const auto R = Aquamarine::mscMergeCells({{64, 96, 16, 16}}, CAP, W, H);
        CHECK(R.size() == 1 && R[0].x == 64 && R[0].y == 96 && R[0].w == 16 && R[0].h == 16);
    }

    {
        std::vector<SMSCDamageRect> cells;
        for (int x = 0; x < 38; ++x)
            cells.push_back({100 + x * 16, 600, 16, 16});
        const auto R = Aquamarine::mscMergeCells(cells, CAP, W, H);
        CHECK(R.size() == 1 && R[0].x == 100 && R[0].y == 600 && R[0].w == 38 * 16 && R[0].h == 16);
    }

    {
        const auto R = Aquamarine::mscMergeCells({{0, 0, 16, 16}, {0, 16, 16, 16}, {0, 32, 16, 16}}, CAP, W, H);
        CHECK(R.size() == 1 && R[0].h == 48);
    }

    {
        const auto R = Aquamarine::mscMergeCells({{100, 0, 200, 13}, {100, 13, 200, 29}, {100, 42, 200, 58}}, CAP, W, H);
        CHECK(R.size() == 1 && R[0].x == 100 && R[0].y == 0 && R[0].w == 200 && R[0].h == 100);
    }

    {
        const auto R = Aquamarine::mscMergeCells({{0, 0, 16, 16}, {32, 16, 16, 16}}, CAP, W, H);
        CHECK(R.size() == 2);
    }

    {
        std::vector<SMSCDamageRect> cells;
        for (int y = 0; y < 20; ++y)
            for (int x = 0; x < 20; ++x)
                cells.push_back({200 + x * 16, 300 + y * 16, 16, 16});
        const auto R = Aquamarine::mscMergeCells(cells, CAP, W, H);
        CHECK(R.size() == 1 && R[0].w == 320 && R[0].h == 320);
    }

    {
        const uint32_t              w = 1920, h = 1080;
        std::vector<SMSCDamageRect> cells;
        for (int x = 0; x < 4; ++x)
            cells.push_back({x * 16, 1072, 16, 8});
        const auto R = Aquamarine::mscMergeCells(cells, CAP, w, h);
        CHECK(allInside(R, w, h));
        CHECK(R.size() == 1 && R[0].y == 1072 && R[0].h == 8 && R[0].w == 64);
    }

    {
        const uint32_t              w = 1920, h = 1080;
        std::vector<SMSCDamageRect> cells = {{1904, 1064, 16, 16}, {1904, 1072, 16, 8}, {1919, 0, 16, 16}};
        const auto                  R     = Aquamarine::mscMergeCells(cells, CAP, w, h);
        CHECK(allInside(R, w, h));
    }

    {
        std::vector<SMSCDamageRect> cells;
        for (int i = 0; i < 20; ++i) {
            const int px = 80 + (i % 4) * 500, py = 72 + (i / 4) * 200;
            for (int y = 0; y < 4; ++y)
                for (int x = 0; x < 4; ++x)
                    cells.push_back({px + x * 16, py + y * 16, 16, 16});
        }
        const auto R = Aquamarine::mscMergeCells(cells, CAP, W, H);
        CHECK(R.size() <= CAP);
        CHECK(allInside(R, W, H));
        checkCellsCovered(cells, R);
    }

    {
        std::vector<SMSCDamageRect> cells;
        for (int i = 0; i < 40; ++i)
            cells.push_back({(i % 8) * 32, i * 32, 16, 16});
        const auto R = Aquamarine::mscMergeCells(cells, 4, W, H);
        CHECK(R.size() <= 4);
        CHECK(allInside(R, W, H));
        checkCellsCovered(cells, R);
    }

    {
        const auto R = Aquamarine::mscMergeCells({{16, 16, 16, 16}, {64, 64, 16, 16}}, 0, W, H);
        CHECK(R.size() == 1);
        CHECK(allInside(R, W, H));
        CHECK(covers(R, 16, 16) && covers(R, 79, 79));
    }

    {
        const auto R = Aquamarine::mscMergeCells({{0, 0, 16, 16}, {0, 0, 16, 16}, {0, 0, 0, 16}, {0, 0, 16, 0}}, CAP, W, H);
        CHECK(R.size() == 1);
    }

    // Worst-case 4K cell=8 checkerboard (64,800 non-adjacent cells) must stay bounded in time and
    // preserve exact frame clipping and superset coverage across both tight and large caps.
    {
        const uint32_t              FW = 3840, FH = 2160, CELL = 8;
        std::vector<SMSCDamageRect> checker;
        checker.reserve((FW / CELL) * (FH / CELL) / 2);
        for (uint32_t cy = 0; cy < FH / CELL; ++cy) {
            for (uint32_t cx = 0; cx < FW / CELL; ++cx) {
                if (((cx + cy) & 1u) == 0u)
                    checker.push_back({(int32_t)(cx * CELL), (int32_t)(cy * CELL), (int32_t)CELL, (int32_t)CELL});
            }
        }

        for (const uint32_t TESTCAP : {256u, 18724u}) {
            const auto T0 = std::chrono::steady_clock::now();
            const auto R  = Aquamarine::mscMergeCells(checker, TESTCAP, FW, FH);
            const auto MS = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - T0).count();
            CHECK(!R.empty() && R.size() <= TESTCAP);
            CHECK(allInside(R, FW, FH));
            CHECK(MS < 500);
            for (size_t idx = 0; idx < checker.size(); idx += 97) {
                const auto& C = checker[idx];
                CHECK(covers(R, C.x, C.y));
                CHECK(covers(R, C.x + C.w - 1, C.y + C.h - 1));
            }
        }
    }

    std::printf("ScanoutCopyDamage: ok\n");
    return 0;
}
