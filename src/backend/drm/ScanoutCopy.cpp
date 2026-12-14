#include "ScanoutCopy.hpp"
#include "MSCScanGridSpirv.hpp"
#include "Shared.hpp"

#include <aquamarine/backend/DRM.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <string_view>
#include <vector>
#include <drm_fourcc.h>
#include <format>
#include <mutex>
#include <poll.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

using namespace Aquamarine;
using namespace Hyprutils::Memory;
#define SP CSharedPointer
#define WP CWeakPointer

namespace {
    enum class ECopyMode {
        Full,
        Partial,
        Skip
    };

    constexpr double   MSC_DAMAGE_FULL_FRACTION = 0.9;
    constexpr size_t   MSC_MAX_COPY_REGIONS     = 256;
    constexpr uint64_t MSC_REGION_EQUIV_PIXELS  = 256;
    constexpr uint64_t MSC_SCAN_FLOOR_DIVISOR   = 50;

    enum class EDamageMode {
        Off,
        Compositor,
        CompositorGrid,
        Grid
    };

    EDamageMode parseDamageMode() {
        const char* value = getenv("AQ_MSC_DAMAGE");
        if (!value || !*value)
            return EDamageMode::Compositor;
        if (!strcmp(value, "0") || !strcmp(value, "off"))
            return EDamageMode::Off;
        if (!strcmp(value, "1"))
            return EDamageMode::Compositor;
        if (!strcmp(value, "compositor+grid"))
            return EDamageMode::CompositorGrid;
        if (!strcmp(value, "grid"))
            return EDamageMode::Grid;
        return EDamageMode::Compositor;
    }

    EDamageMode damageMode() {
        static const EDamageMode MODE = parseDamageMode();
        return MODE;
    }

    const bool trackDamage = damageMode() != EDamageMode::Off;

    int        statsSeconds() {
        const char* value = getenv("AQ_MSC_STATS");
        if (!value)
            return 60;
        const int seconds = atoi(value);
        return seconds > 0 ? seconds : 0;
    }
    const int MSC_STATS_SECONDS = statsSeconds();

    // The NVIDIA Vulkan ICD can unload its core library during process teardown before global
    // backend destructors run; arming atexit after the static instance wrapper ensures destructors
    // skip Vulkan calls once exit begins.
    std::atomic<bool> driverTearingDown = false;

    void              noteDriverTearingDown() {
        driverTearingDown = true;
    }

    size_t damageBucket(double fraction) {
        static const double BOUNDS[] = {0.000001, 0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.000001};
        for (size_t i = 0; i < std::size(BOUNDS); ++i)
            if (fraction < BOUNDS[i])
                return i;
        return std::size(BOUNDS) - 1;
    }

    // The NVIDIA Vulkan ICD probes DISPLAY when first loaded by the Vulkan loader and blocks if
    // Xwayland has accepted the socket without answering yet. Keeping one VkInstance alive across
    // device rebuilds prevents ICD reload and avoids mutating environ mid-session.
    struct SDisplayGuard {
        std::string saved;
        bool        had = false;

        SDisplayGuard() {
            if (const char* d = getenv("DISPLAY"); d != nullptr) {
                had   = true;
                saved = d;
            }
            unsetenv("DISPLAY");
        }

        ~SDisplayGuard() {
            if (had)
                setenv("DISPLAY", saved.c_str(), 1);
        }
    };

    struct SMSCSharedInstance {
        std::mutex mutex;
        VkInstance instance = VK_NULL_HANDLE;

        ~SMSCSharedInstance() {
            if (instance && !driverTearingDown)
                vkDestroyInstance(instance, nullptr);
        }
    };

    VkInstance acquireSharedInstance(CBackend* logBackend) {
        static SMSCSharedInstance s_shared;
        static const bool         ATEXIT_ARMED = [] {
            std::atexit(noteDriverTearingDown);
            return true;
        }();
        (void)ATEXIT_ARMED;

        std::lock_guard<std::mutex> lock(s_shared.mutex);
        if (s_shared.instance != VK_NULL_HANDLE)
            return s_shared.instance;

        if (logBackend && getenv("DISPLAY") != nullptr)
            logBackend->log(AQ_LOG_DEBUG, "drm: MSC: hiding DISPLAY while the Vulkan instance initialises");
        const SDisplayGuard DISPLAYGUARD;

        uint32_t            apiVersion = VK_API_VERSION_1_1;
        vkEnumerateInstanceVersion(&apiVersion);
        if (apiVersion < VK_API_VERSION_1_1)
            apiVersion = VK_API_VERSION_1_1;

        uint32_t extCount = 0;
        vkEnumerateInstanceExtensionProperties(nullptr, &extCount, nullptr);
        std::vector<VkExtensionProperties> available(extCount);
        vkEnumerateInstanceExtensionProperties(nullptr, &extCount, available.data());

        const char*              wanted[] = {"VK_KHR_external_memory_capabilities", "VK_KHR_external_semaphore_capabilities"};
        std::vector<const char*> enabled;
        for (const auto* W : wanted) {
            const bool HAS = std::ranges::any_of(available, [W](const auto& e) { return std::string_view{e.extensionName} == W; });
            if (HAS)
                enabled.push_back(W);
            else if (logBackend)
                logBackend->log(AQ_LOG_DEBUG, std::format("drm: MSC: instance extension {} not advertised, assuming core (Vulkan 1.2+)", W));
        }

        VkApplicationInfo    app  = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = apiVersion};
        VkInstanceCreateInfo inst = {.sType                   = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                                     .pApplicationInfo        = &app,
                                     .enabledExtensionCount   = (uint32_t)enabled.size(),
                                     .ppEnabledExtensionNames = enabled.data()};
        if (vkCreateInstance(&inst, nullptr, &s_shared.instance) != VK_SUCCESS) {
            s_shared.instance = VK_NULL_HANDLE;
            if (logBackend)
                logBackend->log(AQ_LOG_ERROR, "drm: MSC: vkCreateInstance failed (is the Vulkan loader installed?)");
        }
        return s_shared.instance;
    }

    void initRegionFromBoxes(Hyprutils::Math::CRegion& region, const std::vector<pixman_box32_t>& boxes) {
        pixman_region32_fini(region.pixman());
        if (boxes.empty())
            pixman_region32_init(region.pixman());
        else
            pixman_region32_init_rects(region.pixman(), boxes.data(), (int)boxes.size());
    }

    void initRegionFromDamageRects(Hyprutils::Math::CRegion& region, const std::vector<SMSCDamageRect>& rects, std::vector<pixman_box32_t>& scratchBoxes) {
        scratchBoxes.clear();
        scratchBoxes.reserve(rects.size());
        for (const auto& R : rects) {
            if (R.w > 0 && R.h > 0)
                scratchBoxes.push_back({R.x, R.y, R.x + R.w, R.y + R.h});
        }
        initRegionFromBoxes(region, scratchBoxes);
    }

    uint64_t regionPixelArea(const Hyprutils::Math::CRegion& region) {
        int                   cnt   = 0;
        const pixman_box32_t* boxes = pixman_region32_rectangles(region.pixman(), &cnt);
        uint64_t              area  = 0;
        for (int i = 0; i < cnt; ++i) {
            if (boxes[i].x2 > boxes[i].x1 && boxes[i].y2 > boxes[i].y1)
                area += (uint64_t)(boxes[i].x2 - boxes[i].x1) * (uint64_t)(boxes[i].y2 - boxes[i].y1);
        }
        return area;
    }

    void mergeVerticalRuns(std::vector<SMSCDamageRect>& runs, std::vector<SMSCDamageRect>& out) {
        std::sort(runs.begin(), runs.end(), [](const auto& a, const auto& b) {
            if (a.x != b.x)
                return a.x < b.x;
            if (a.w != b.w)
                return a.w < b.w;
            return a.y < b.y;
        });

        out.clear();
        out.reserve(runs.size());
        for (const auto& R : runs) {
            if (R.w <= 0 || R.h <= 0)
                continue;
            if (!out.empty() && out.back().x == R.x && out.back().w == R.w && R.y <= out.back().y + out.back().h) {
                const int32_t Y1 = std::max(out.back().y + out.back().h, R.y + R.h);
                out.back().h     = Y1 - out.back().y;
            } else
                out.push_back(R);
        }
    }
}

CMSCBuffer::CMSCBuffer(SP<CMSCTransfer> transfer, unsigned width, unsigned height, uint32_t fourcc) : m_transfer(transfer) {
    const auto VKFMT = mscVkFormat(fourcc);
    if (VKFMT == VK_FORMAT_UNDEFINED || !m_transfer) {
        m_attrs.success = false;
        return;
    }

    m_storage.stride         = mscStrideFor(width);
    const VkDeviceSize BYTES = (VkDeviceSize)m_storage.stride * height;

    if (!m_transfer->allocateDestinationStorage(BYTES, m_storage)) {
        m_attrs.success = false;
        return;
    }

    size               = Hyprutils::Math::Vector2D{(double)width, (double)height};
    opaque             = false;
    m_attrs.success    = true;
    m_attrs.size       = size;
    m_attrs.format     = fourcc;
    m_attrs.modifier   = DRM_FORMAT_MOD_LINEAR;
    m_attrs.planes     = 1;
    m_attrs.fds        = {-1, -1, -1, -1};
    m_attrs.fds[0]     = m_storage.fd;
    m_attrs.strides[0] = m_storage.stride;
    m_attrs.offsets[0] = 0;
}

CMSCBuffer::~CMSCBuffer() {
    events.destroy.emit();

    if (m_transfer) {
        m_transfer->retireDestination(*this);
        m_transfer->freeDestinationStorage(m_storage);
    }
}

eBufferCapability CMSCBuffer::caps() {
    return BUFFER_CAPABILITY_NONE;
}

eBufferType CMSCBuffer::type() {
    return BUFFER_TYPE_DMABUF;
}

void CMSCBuffer::update(const Hyprutils::Math::CRegion&) {
    ;
}

bool CMSCBuffer::isSynchronous() {
    return false;
}

bool CMSCBuffer::good() {
    return m_attrs.success;
}

SDMABUFAttrs CMSCBuffer::dmabuf() {
    return m_attrs;
}

SMSCBufferStorage& CMSCBuffer::storage() {
    return m_storage;
}

const Hyprutils::Math::CRegion& CMSCBuffer::pendingDamage() const {
    return m_pendingDamage;
}

bool CMSCBuffer::seeded() const {
    return m_seeded;
}

void CMSCBuffer::markSynced() {
    m_pendingDamage.clear();
    m_seeded = true;
}

void CMSCBuffer::accumulateDamage(const Hyprutils::Math::CRegion& region) {
    m_pendingDamage.add(region);
}

struct CMSCTransfer::SOutputScanState {
    uintptr_t                key = 0;
    std::vector<WP<IBuffer>> destinations;

    VkImage                  shadow       = VK_NULL_HANDLE;
    VkDeviceMemory           shadowMem    = VK_NULL_HANDLE;
    VkImageView              shadowView   = VK_NULL_HANDLE;
    uint32_t                 shadowW      = 0;
    uint32_t                 shadowH      = 0;
    uint32_t                 shadowFourcc = 0;
    bool                     shadowFresh  = true;
    Hyprutils::Math::CRegion shadowStale;

    VkImage                  blinkImage  = VK_NULL_HANDLE;
    VkDeviceMemory           blinkMem    = VK_NULL_HANDLE;
    VkImageView              blinkView   = VK_NULL_HANDLE;
    uint32_t                 blinkW      = 0;
    uint32_t                 blinkH      = 0;
    uint32_t                 blinkFourcc = 0;

    void                     destroyShadow(VkDevice dev) {
        if (shadowView)
            vkDestroyImageView(dev, shadowView, nullptr);
        if (shadow)
            vkDestroyImage(dev, shadow, nullptr);
        if (shadowMem)
            vkFreeMemory(dev, shadowMem, nullptr);
        shadowView   = VK_NULL_HANDLE;
        shadow       = VK_NULL_HANDLE;
        shadowMem    = VK_NULL_HANDLE;
        shadowW      = 0;
        shadowH      = 0;
        shadowFourcc = 0;
        shadowFresh  = true;
        shadowStale.clear();
    }

    void destroyBlink(VkDevice dev) {
        if (blinkView)
            vkDestroyImageView(dev, blinkView, nullptr);
        if (blinkImage)
            vkDestroyImage(dev, blinkImage, nullptr);
        if (blinkMem)
            vkFreeMemory(dev, blinkMem, nullptr);
        blinkView   = VK_NULL_HANDLE;
        blinkImage  = VK_NULL_HANDLE;
        blinkMem    = VK_NULL_HANDLE;
        blinkW      = 0;
        blinkH      = 0;
        blinkFourcc = 0;
    }

    void destroy(VkDevice dev) {
        destroyShadow(dev);
        destroyBlink(dev);
        destinations.clear();
    }
};

struct CMSCTransfer::SImpl {
    VkInstance                       instance         = VK_NULL_HANDLE;
    VkPhysicalDevice                 physical         = VK_NULL_HANDLE;
    VkDevice                         device           = VK_NULL_HANDLE;
    VkQueue                          queue            = VK_NULL_HANDLE;
    uint32_t                         queueFamily      = 0;
    bool                             useCopyEngine    = true;
    VkCommandPool                    commandPool      = VK_NULL_HANDLE;
    PFN_vkImportSemaphoreFdKHR       importSemaphore  = nullptr;
    PFN_vkGetSemaphoreFdKHR          getSemaphoreFd   = nullptr;
    PFN_vkGetMemoryFdPropertiesKHR   getMemoryFdProps = nullptr;
    PFN_vkGetMemoryFdKHR             getMemoryFd      = nullptr;
    VkPhysicalDeviceMemoryProperties memProps{};

    struct SSource {
        WP<IBuffer>    src;
        VkImage        image    = VK_NULL_HANDLE;
        VkDeviceMemory memory   = VK_NULL_HANDLE;
        VkImageView    view     = VK_NULL_HANDLE;
        uint32_t       format   = 0;
        uint64_t       modifier = 0;
        uint64_t       width = 0, height = 0, stride = 0, offset = 0;
        int            slotsUsing = 0;
        uint64_t       lastUse    = 0;
        uint64_t       id         = 0;

        void           destroy(VkDevice dev) {
            if (view)
                vkDestroyImageView(dev, view, nullptr);
            if (image)
                vkDestroyImage(dev, image, nullptr);
            if (memory)
                vkFreeMemory(dev, memory, nullptr);
            view   = VK_NULL_HANDLE;
            image  = VK_NULL_HANDLE;
            memory = VK_NULL_HANDLE;
        }
    };

    struct SSlot {
        VkCommandBuffer command   = VK_NULL_HANDLE;
        VkFence         fence     = VK_NULL_HANDLE;
        VkSemaphore     outgoing  = VK_NULL_HANDLE;
        VkSemaphore     incoming  = VK_NULL_HANDLE;
        uint64_t        sourceId  = 0;
        uint64_t        submitSeq = 0;
    };

    std::vector<SOutputScanState> outputStates;
    std::vector<SSource>          sources;
    uint64_t                      sourceCounter = 0, useCounter = 0, submitCounter = 0;
    SSlot                         slots[3];
    size_t                        nextSlot = 0;
    uint64_t                      copies = 0, gpuWaits = 0, hostWaits = 0, slotWaits = 0;

    uint64_t                      damageFull = 0, damagePartial = 0, damageSkipped = 0;
    uint64_t                      damageRects = 0, damagePixels = 0, damageFramePixels = 0;
    uint64_t                      damageBuckets[8] = {};
    uint64_t damageFullNoTracking = 0, damageFullSizeMismatch = 0, damageFullUnseeded = 0, damageFullNoDamage = 0, damageFullManyRects = 0, damageFullMuchArea = 0;
    uint64_t damageTrackedFrames = 0, damageOwedPixels = 0, damageTrackedMovedPixels = 0, damageTrackedFramePixels = 0;
    std::chrono::steady_clock::time_point lastStats{}, started{};
    static constexpr size_t               MAXSOURCES = 16;

    std::mutex                            mutex;

    uint32_t                              scanFamily   = UINT32_MAX;
    VkQueue                               scanQueue    = VK_NULL_HANDLE;
    VkCommandPool                         scanPool     = VK_NULL_HANDLE;
    VkCommandBuffer                       scanCmd      = VK_NULL_HANDLE;
    VkFence                               scanFence    = VK_NULL_HANDLE;
    VkSemaphore                           scanIncoming = VK_NULL_HANDLE;
    VkQueryPool                           scanQPool    = VK_NULL_HANDLE;
    VkSampler                             scanSampler  = VK_NULL_HANDLE;
    bool                                  scanGuard    = false;

    VkDescriptorSetLayout                 scanDSL    = VK_NULL_HANDLE;
    VkDescriptorPool                      scanDPool  = VK_NULL_HANDLE;
    VkDescriptorSet                       scanDS     = VK_NULL_HANDLE;
    VkPipelineLayout                      scanLayout = VK_NULL_HANDLE;
    VkPipeline                            scanPipe8  = VK_NULL_HANDLE;
    VkPipeline                            scanPipe10 = VK_NULL_HANDLE;

    VkBuffer                              scanDirty     = VK_NULL_HANDLE;
    VkDeviceMemory                        scanDirtyMem  = VK_NULL_HANDLE;
    void*                                 scanDirtyPtr  = nullptr;
    VkDeviceSize                          scanDirtySize = 0;
    VkDeviceSize                          scanCandsSize = 0;
    VkBuffer                              scanCands     = VK_NULL_HANDLE;
    VkDeviceMemory                        scanCandsMem  = VK_NULL_HANDLE;
    void*                                 scanCandsPtr  = nullptr;

    bool                                  blinkEnabled = false;
    uint32_t                              cellSize     = 64;

    uint64_t                              scanFrames = 0, scanCells = 0, scanDirtyCells = 0, scanNs = 0, scanGpuNs = 0;

    bool                                  scanDescDirty     = true;
    VkImageView                           boundStorageView  = VK_NULL_HANDLE;
    uint32_t                              maxScanWorkGroups = 0;
    double                                timestampPeriod   = 0.0;
    uint64_t                              timestampMask     = 0;

    std::vector<VkBufferImageCopy>        scratchRegions;
    std::vector<VkBufferImageCopy>        scratchTinted;
    std::vector<SMSCDamageRect>           scratchCells;
    std::vector<SMSCDamageRect>           scratchScanned;
    std::vector<SMSCDamageRect>           scratchStrips;
    std::vector<pixman_box32_t>           scratchBoxes;
};

std::vector<Aquamarine::SMSCDamageRect> Aquamarine::mscMergeCells(const std::vector<SMSCDamageRect>& cells, uint32_t cap, uint32_t frameW, uint32_t frameH) {
    std::vector<SMSCDamageRect> out;
    if (cells.empty() || frameW == 0 || frameH == 0)
        return out;

    const uint32_t              EFFCAP = std::max<uint32_t>(cap, 1u);

    std::vector<SMSCDamageRect> sorted;
    sorted.reserve(cells.size());
    for (const auto& C : cells) {
        if (C.w <= 0 || C.h <= 0 || C.x < 0 || C.y < 0 || C.x >= (int32_t)frameW || C.y >= (int32_t)frameH)
            continue;
        sorted.push_back({C.x, C.y, std::min<int32_t>(C.w, (int32_t)frameW - C.x), std::min<int32_t>(C.h, (int32_t)frameH - C.y)});
    }
    if (sorted.empty())
        return out;

    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
        if (a.y != b.y)
            return a.y < b.y;
        if (a.x != b.x)
            return a.x < b.x;
        if (a.h != b.h)
            return a.h < b.h;
        return a.w < b.w;
    });
    sorted.erase(std::unique(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.x == b.x && a.y == b.y && a.w == b.w && a.h == b.h; }), sorted.end());

    std::vector<SMSCDamageRect> runs;
    runs.reserve(sorted.size());
    for (size_t i = 0; i < sorted.size();) {
        const int32_t y = sorted[i].y;
        size_t        j = i;
        while (j < sorted.size() && sorted[j].y == y)
            ++j;

        for (size_t k = i; k < j;) {
            const int32_t X    = sorted[k].x;
            const int32_t rowH = sorted[k].h;
            int32_t       w    = sorted[k].w;
            size_t        m    = k + 1;
            while (m < j && sorted[m].h == rowH && sorted[m].x == X + w && X + w < (int32_t)frameW) {
                w += std::min<int32_t>(sorted[m].w, (int32_t)frameW - (X + w));
                ++m;
            }
            runs.push_back({X, y, w, rowH});
            k = m;
        }
        i = j;
    }

    mergeVerticalRuns(runs, out);

    // Bound the input to the O(N^3) cheapest-pair reduction by snapping dense scattered patterns
    // (such as fine-cell dithered checkerboards) onto progressively coarser power-of-two grids.
    if (out.size() > EFFCAP && out.size() > MSC_MAX_COPY_REGIONS) {
        std::vector<uint8_t> mask;
        uint32_t             grid = 16;
        while (out.size() > EFFCAP && out.size() > MSC_MAX_COPY_REGIONS) {
            while ((uint64_t)((frameW + grid - 1) / grid) * (uint64_t)((frameH + grid - 1) / grid) > 262144ull && grid < (1u << 20))
                grid <<= 1;

            const uint32_t COLS = (frameW + grid - 1) / grid;
            const uint32_t ROWS = (frameH + grid - 1) / grid;
            mask.assign((size_t)COLS * (size_t)ROWS, 0);

            for (const auto& R : out) {
                const uint32_t CX0 = (uint32_t)R.x / grid;
                const uint32_t CY0 = (uint32_t)R.y / grid;
                const uint32_t CX1 = std::min<uint32_t>(COLS - 1, (uint32_t)(R.x + R.w - 1) / grid);
                const uint32_t CY1 = std::min<uint32_t>(ROWS - 1, (uint32_t)(R.y + R.h - 1) / grid);
                for (uint32_t cy = CY0; cy <= CY1; ++cy)
                    std::memset(mask.data() + (size_t)cy * COLS + CX0, 1, (size_t)(CX1 - CX0 + 1));
            }

            runs.clear();
            for (uint32_t cy = 0; cy < ROWS; ++cy) {
                const int32_t  Y0   = (int32_t)(cy * grid);
                const int32_t  ROWH = std::min<int32_t>((int32_t)grid, (int32_t)frameH - Y0);
                const uint8_t* ROW  = mask.data() + (size_t)cy * COLS;
                uint32_t       cx   = 0;
                while (cx < COLS) {
                    if (!ROW[cx]) {
                        ++cx;
                        continue;
                    }
                    const uint32_t START = cx;
                    while (cx < COLS && ROW[cx])
                        ++cx;
                    const int32_t X0 = (int32_t)(START * grid);
                    const int32_t X1 = std::min<int32_t>((int32_t)(cx * grid), (int32_t)frameW);
                    runs.push_back({X0, Y0, X1 - X0, ROWH});
                }
            }

            mergeVerticalRuns(runs, out);
            if (COLS <= 1 && ROWS <= 1)
                break;
            grid <<= 1;
        }
    }

    while (out.size() > EFFCAP && out.size() > 1) {
        uint64_t best = UINT64_MAX;
        size_t   bi = 0, bj = 1;
        for (size_t i = 0; i < out.size(); ++i) {
            for (size_t j = i + 1; j < out.size(); ++j) {
                const int32_t  x0   = std::min(out[i].x, out[j].x);
                const int32_t  y0   = std::min(out[i].y, out[j].y);
                const int32_t  x1   = std::max(out[i].x + out[i].w, out[j].x + out[j].w);
                const int32_t  y1   = std::max(out[i].y + out[i].h, out[j].y + out[j].h);
                const uint64_t area = (uint64_t)(x1 - x0) * (uint64_t)(y1 - y0);
                const uint64_t own  = (uint64_t)out[i].w * out[i].h + (uint64_t)out[j].w * out[j].h;
                if (area - own < best) {
                    best = area - own;
                    bi   = i;
                    bj   = j;
                }
            }
        }

        const SMSCDamageRect A = out[bi], B = out[bj];
        const int32_t        x0 = std::min(A.x, B.x), y0 = std::min(A.y, B.y);
        const int32_t        x1 = std::min<int32_t>(std::max(A.x + A.w, B.x + B.w), (int32_t)frameW);
        const int32_t        y1 = std::min<int32_t>(std::max(A.y + A.h, B.y + B.h), (int32_t)frameH);
        out[bi]                 = {x0, y0, x1 - x0, y1 - y0};
        out.erase(out.begin() + (long)bj);
    }

    return out;
}

SP<CMSCTransfer> CMSCTransfer::create(WP<CDRMBackend> primary, SP<CBackend> logBackend, bool useCopyEngine) {
    auto transfer  = SP<CMSCTransfer>(new CMSCTransfer(primary, logBackend, useCopyEngine));
    transfer->self = transfer;
    if (!transfer->good())
        return nullptr;
    return transfer;
}

CMSCTransfer::CMSCTransfer(WP<CDRMBackend> primary, SP<CBackend> logBackend, bool useCopyEngine) : m_primary(primary), m_backend(logBackend) {
    m_impl                = std::make_unique<SImpl>();
    m_impl->useCopyEngine = useCopyEngine;
    m_impl->started = m_impl->lastStats = std::chrono::steady_clock::now();

    const int RENDERFD = m_primary->drmRenderNodeFD();
    if (RENDERFD < 0) {
        log(AQ_LOG_ERROR, "drm: MSC: the compose backend has no render node");
        return;
    }

    struct stat st;
    if (fstat(RENDERFD, &st)) {
        log(AQ_LOG_ERROR, "drm: MSC: cannot stat the compose render node");
        return;
    }
    const uint32_t TARGETMAJOR = major(st.st_rdev), TARGETMINOR = minor(st.st_rdev);

    m_impl->instance = acquireSharedInstance(logBackend.get());
    if (!m_impl->instance)
        return;

    VkPhysicalDevice devices[16];
    uint32_t         count      = (uint32_t)std::size(devices);
    const VkResult   ENUMRESULT = vkEnumeratePhysicalDevices(m_impl->instance, &count, devices);
    if (ENUMRESULT != VK_SUCCESS && ENUMRESULT != VK_INCOMPLETE) {
        log(AQ_LOG_ERROR, std::format("drm: MSC: enumerating Vulkan devices failed (VkResult {})", (int)ENUMRESULT));
        return;
    }
    if (ENUMRESULT == VK_INCOMPLETE)
        log(AQ_LOG_DEBUG,
            std::format("drm: MSC: more than {} Vulkan devices present, considering the first {} (the compose render node is matched by DRM major:minor)", std::size(devices),
                        count));
    for (uint32_t i = 0; i < count; ++i) {
        VkPhysicalDeviceDrmPropertiesEXT drm   = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2      props = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &drm};
        vkGetPhysicalDeviceProperties2(devices[i], &props);
        if (drm.hasRender && drm.renderMajor == TARGETMAJOR && drm.renderMinor == TARGETMINOR) {
            m_impl->physical = devices[i];
            break;
        }
    }

    if (!m_impl->physical) {
        log(AQ_LOG_ERROR, std::format("drm: MSC: no Vulkan device for the compose render node {}:{}, refusing to use another GPU", TARGETMAJOR, TARGETMINOR));
        for (uint32_t i = 0; i < count; ++i) {
            VkPhysicalDeviceDrmPropertiesEXT drm   = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT};
            VkPhysicalDeviceProperties2      props = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &drm};
            vkGetPhysicalDeviceProperties2(devices[i], &props);
            log(AQ_LOG_ERROR,
                std::format("drm: MSC:   candidate {} vendor 0x{:x} render {}:{}", props.properties.deviceName, props.properties.vendorID, drm.hasRender ? drm.renderMajor : -1,
                            drm.hasRender ? drm.renderMinor : -1));
        }
        return;
    }

    {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(m_impl->physical, &props);
        log(AQ_LOG_DEBUG, std::format("drm: MSC: copy engine {} (vendor 0x{:x}) on render node {}:{}", props.deviceName, props.vendorID, TARGETMAJOR, TARGETMINOR));
        m_impl->maxScanWorkGroups = props.limits.maxComputeWorkGroupCount[0];
        m_impl->timestampPeriod   = props.limits.timestampPeriod;
    }

    VkQueueFamilyProperties families[32];
    count = (uint32_t)std::size(families);
    vkGetPhysicalDeviceQueueFamilyProperties(m_impl->physical, &count, families);
    bool found = false;
    if (m_impl->useCopyEngine) {
        for (uint32_t i = 0; i < count; ++i) {
            if (!families[i].queueCount)
                continue;
            if ((families[i].queueFlags & VK_QUEUE_TRANSFER_BIT) && !(families[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))) {
                m_impl->queueFamily = i;
                found               = true;
                break;
            }
        }
        if (!found)
            log(AQ_LOG_ERROR, "drm: MSC: AQ_MSC_QUEUE=transfer, but this device exposes no transfer-only queue family; refusing to fall back to graphics");
    } else {
        for (uint32_t i = 0; i < count; ++i) {
            if (families[i].queueCount && (families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
                m_impl->queueFamily = i;
                found               = true;
                break;
            }
        }
        if (!found)
            log(AQ_LOG_ERROR, "drm: MSC: AQ_MSC_QUEUE=graphics, but this device exposes no graphics queue family");
    }
    if (!found)
        return;

    const EDamageMode DMODE = damageMode();
    const bool        SCAN  = DMODE == EDamageMode::CompositorGrid || DMODE == EDamageMode::Grid;
    m_impl->blinkEnabled =
        [] {
            const char* value = getenv("AQ_MSC_DAMAGE_BLINK");
            return value && *value && !(value[0] == '0' && value[1] == '\0');
        }() &&
        trackDamage;
    const bool NEEDCS = SCAN || m_impl->blinkEnabled;

    if (NEEDCS) {
        m_impl->scanFamily = mscPickScanFamily(families, count);
        if (m_impl->scanFamily != UINT32_MAX) {
            const uint32_t VALIDBITS = families[m_impl->scanFamily].timestampValidBits;
            m_impl->timestampMask    = VALIDBITS >= 64 ? ~0ull : ((1ull << VALIDBITS) - 1);
        }
        if (m_impl->scanFamily == UINT32_MAX) {
            log(AQ_LOG_ERROR,
                "drm: MSC: AQ_MSC_DAMAGE/BLINK needs a compute queue, and this device has none; refusing to start (set AQ_MSC_DAMAGE=compositor and "
                "unset AQ_MSC_DAMAGE_BLINK, or AQ_MSC=0)");
            return;
        }

        if (SCAN) {
            if (const char* CELL = getenv("AQ_MSC_GRID_DAMAGE_CELL")) {
                const int VALUE = atoi(CELL);
                if (VALUE < 8 || VALUE > 512 || (VALUE & (VALUE - 1)) != 0) {
                    log(AQ_LOG_ERROR, std::format("drm: MSC: AQ_MSC_GRID_DAMAGE_CELL must be a power of two from 8 to 512 (got {}), refusing to start", CELL));
                    return;
                }
                m_impl->cellSize = (uint32_t)VALUE;
            }
        }
    }

    const std::string_view MODENAME = DMODE == EDamageMode::Off ? "off" :
        DMODE == EDamageMode::Grid                              ? "on, whole-frame grid scan" :
        DMODE == EDamageMode::CompositorGrid                    ? "on, compositor damage refined by the grid scan" :
                                                                  "on, from the compositor's damage";
    log(AQ_LOG_DEBUG, std::format("drm: MSC: damage tracking {}", MODENAME));
    log(AQ_LOG_DEBUG, std::format("drm: MSC: copy queue family {} ({})", m_impl->queueFamily, m_impl->useCopyEngine ? "transfer-only, the async copy engine" : "graphics"));

    const float             priorities[2] = {0.0f, 0.0f};
    VkDeviceQueueCreateInfo queues[2]     = {};
    uint32_t                queueCount    = 1;
    const bool              SHAREDFAMILY  = NEEDCS && m_impl->scanFamily == m_impl->queueFamily;
    const uint32_t          SCANQUEUEIDX  = SHAREDFAMILY && families[m_impl->queueFamily].queueCount >= 2 ? 1u : 0u;
    queues[0] = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = m_impl->queueFamily, .queueCount = 1u + SCANQUEUEIDX, .pQueuePriorities = priorities};
    if (NEEDCS && !SHAREDFAMILY) {
        queues[1]  = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = m_impl->scanFamily, .queueCount = 1, .pQueuePriorities = priorities};
        queueCount = 2;
    }
    const char*        devExts[] = {"VK_KHR_external_memory_fd", "VK_KHR_external_semaphore_fd", "VK_EXT_external_memory_dma_buf", "VK_EXT_image_drm_format_modifier",
                                    "VK_EXT_queue_family_foreign"};
    VkDeviceCreateInfo dev       = {.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                                    .queueCreateInfoCount    = queueCount,
                                    .pQueueCreateInfos       = queues,
                                    .enabledExtensionCount   = (uint32_t)std::size(devExts),
                                    .ppEnabledExtensionNames = devExts};
    if (vkCreateDevice(m_impl->physical, &dev, nullptr, &m_impl->device) != VK_SUCCESS) {
        log(AQ_LOG_ERROR,
            "drm: MSC: vkCreateDevice failed (needs VK_KHR_external_memory_fd, VK_KHR_external_semaphore_fd, VK_EXT_external_memory_dma_buf, "
            "VK_EXT_image_drm_format_modifier and VK_EXT_queue_family_foreign)");
        return;
    }
    vkGetDeviceQueue(m_impl->device, m_impl->queueFamily, 0, &m_impl->queue);
    if (NEEDCS)
        vkGetDeviceQueue(m_impl->device, m_impl->scanFamily, SCANQUEUEIDX, &m_impl->scanQueue);

    VkCommandPoolCreateInfo pool = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = m_impl->queueFamily};
    if (vkCreateCommandPool(m_impl->device, &pool, nullptr, &m_impl->commandPool) != VK_SUCCESS)
        return;
    VkCommandBufferAllocateInfo cmd = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = m_impl->commandPool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 3};
    VkCommandBuffer commands[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    if (vkAllocateCommandBuffers(m_impl->device, &cmd, commands) != VK_SUCCESS)
        return;
    VkExportSemaphoreCreateInfo exportSem = {.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO, .handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT};
    VkSemaphoreCreateInfo       sem       = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &exportSem};
    VkSemaphoreCreateInfo       incoming  = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkFenceCreateInfo           fence     = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .flags = VK_FENCE_CREATE_SIGNALED_BIT};
    for (size_t i = 0; i < 3; ++i) {
        m_impl->slots[i].command = commands[i];
        if (vkCreateFence(m_impl->device, &fence, nullptr, &m_impl->slots[i].fence) != VK_SUCCESS)
            return;
        if (vkCreateSemaphore(m_impl->device, &sem, nullptr, &m_impl->slots[i].outgoing) != VK_SUCCESS)
            return;
        if (vkCreateSemaphore(m_impl->device, &incoming, nullptr, &m_impl->slots[i].incoming) != VK_SUCCESS)
            return;
    }

    m_impl->importSemaphore  = (PFN_vkImportSemaphoreFdKHR)vkGetDeviceProcAddr(m_impl->device, "vkImportSemaphoreFdKHR");
    m_impl->getSemaphoreFd   = (PFN_vkGetSemaphoreFdKHR)vkGetDeviceProcAddr(m_impl->device, "vkGetSemaphoreFdKHR");
    m_impl->getMemoryFdProps = (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(m_impl->device, "vkGetMemoryFdPropertiesKHR");
    m_impl->getMemoryFd      = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(m_impl->device, "vkGetMemoryFdKHR");
    vkGetPhysicalDeviceMemoryProperties(m_impl->physical, &m_impl->memProps);

    m_impl->scanGuard = NEEDCS;
    m_bad             = false;
    if (NEEDCS && !scanInit()) {
        m_bad = true;
        fprintf(stderr,
                "MSC: the grid damage pass could not be created; refusing to start (set AQ_MSC_DAMAGE=compositor and unset "
                "AQ_MSC_DAMAGE_BLINK to start without it)\n");
        return;
    }
}

CMSCTransfer::~CMSCTransfer() {
    if (!m_impl)
        return;
    if (m_impl->device && !driverTearingDown) {
        vkDeviceWaitIdle(m_impl->device);

        for (const auto& SLOT : m_impl->slots) {
            if (SLOT.outgoing)
                vkDestroySemaphore(m_impl->device, SLOT.outgoing, nullptr);
            if (SLOT.incoming)
                vkDestroySemaphore(m_impl->device, SLOT.incoming, nullptr);
            if (SLOT.fence)
                vkDestroyFence(m_impl->device, SLOT.fence, nullptr);
        }
        for (auto& SOURCE : m_impl->sources)
            SOURCE.destroy(m_impl->device);
        m_impl->sources.clear();
        scanDestroy();
        if (m_impl->commandPool)
            vkDestroyCommandPool(m_impl->device, m_impl->commandPool, nullptr);
        vkDestroyDevice(m_impl->device, nullptr);
    }
}

bool CMSCTransfer::good() {
    return !m_bad && m_impl && m_impl->device;
}

WP<CDRMBackend> CMSCTransfer::primary() {
    return m_primary;
}

bool CMSCTransfer::allocateDestinationStorage(VkDeviceSize bytes, SMSCBufferStorage& out) {
    out.device = m_impl->device;

    VkExternalMemoryBufferCreateInfo external = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
    VkBufferCreateInfo               opts     = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = &external, .size = bytes, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    if (vkCreateBuffer(m_impl->device, &opts, nullptr, &out.buffer) != VK_SUCCESS)
        return false;

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(m_impl->device, out.buffer, &req);

    // Non-device-local coherent system memory is required so the secondary display GPU can scan out
    // the exported dma-buf directly; device-local BAR/VRAM heaps fail KMS import on i915.
    const auto& mem  = m_impl->memProps;
    uint32_t    type = UINT32_MAX;
    for (uint32_t i = 0; i < mem.memoryTypeCount; ++i) {
        const auto FLAGS = mem.memoryTypes[i].propertyFlags;
        if (!(req.memoryTypeBits & (1u << i)) || !(FLAGS & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) || !(FLAGS & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
            continue;

        const bool DEVICELOCAL = (mem.memoryHeaps[mem.memoryTypes[i].heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
        if (!DEVICELOCAL) {
            type = i;
            break;
        }
        if (type == UINT32_MAX)
            type = i;
    }
    if (type != UINT32_MAX)
        log(AQ_LOG_DEBUG,
            std::format("drm: MSC dst memory type {} heap {} device-local {} (system memory is required for scanout)", type, mem.memoryTypes[type].heapIndex,
                        (mem.memoryHeaps[mem.memoryTypes[type].heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0));
    if (type == UINT32_MAX) {
        vkDestroyBuffer(m_impl->device, out.buffer, nullptr);
        out.buffer = VK_NULL_HANDLE;
        return false;
    }

    VkExportMemoryAllocateInfo    exportInfo = {.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
    VkMemoryDedicatedAllocateInfo dedicated  = {.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, .pNext = &exportInfo, .buffer = out.buffer};
    VkMemoryAllocateInfo          alloc      = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &dedicated, .allocationSize = req.size, .memoryTypeIndex = type};
    if (vkAllocateMemory(m_impl->device, &alloc, nullptr, &out.memory) != VK_SUCCESS) {
        vkDestroyBuffer(m_impl->device, out.buffer, nullptr);
        out.buffer = VK_NULL_HANDLE;
        return false;
    }
    if (vkBindBufferMemory(m_impl->device, out.buffer, out.memory, 0) != VK_SUCCESS) {
        freeDestinationStorage(out);
        return false;
    }

    const auto           get  = m_impl->getMemoryFd;
    VkMemoryGetFdInfoKHR info = {.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR, .memory = out.memory, .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
    int                  fd   = -1;
    if (!get || get(m_impl->device, &info, &fd) != VK_SUCCESS) {
        freeDestinationStorage(out);
        return false;
    }
    out.fd = fd;

    return true;
}

void CMSCTransfer::retireDestination(CMSCBuffer& buf) {
    if (!m_impl || driverTearingDown || !buf.m_storage.device || buf.m_lastCopySeq == 0 || buf.m_lastSlot >= 3)
        return;

    std::lock_guard<std::mutex> lock(m_impl->mutex);
    if (!m_impl->device || m_impl->device != buf.m_storage.device)
        return;

    auto& SLOT = m_impl->slots[buf.m_lastSlot];
    if (SLOT.fence && SLOT.submitSeq == buf.m_lastCopySeq)
        vkWaitForFences(m_impl->device, 1, &SLOT.fence, VK_TRUE, 1000000000);
    buf.m_lastCopySeq = 0;
}

void CMSCTransfer::freeDestinationStorage(SMSCBufferStorage& s) {
    if (s.fd >= 0)
        close(s.fd);
    if (s.device && !driverTearingDown) {
        if (s.buffer)
            vkDestroyBuffer(s.device, s.buffer, nullptr);
        if (s.memory)
            vkFreeMemory(s.device, s.memory, nullptr);
    }
    s.fd     = -1;
    s.buffer = VK_NULL_HANDLE;
    s.memory = VK_NULL_HANDLE;
}

SP<IBuffer> CMSCTransfer::allocateDestination(uint32_t fourcc, const Hyprutils::Math::Vector2D& size) {
    if (!good() || !self)
        return nullptr;
    return SP<IBuffer>(new CMSCBuffer(self.lock(), (unsigned)size.x, (unsigned)size.y, fourcc));
}

int CMSCTransfer::acquireSource(const SP<IBuffer>& src, const SDMABUFAttrs& attrs, VkFormat format) {
    for (size_t i = 0; i < m_impl->sources.size(); ++i) {
        const auto& SOURCE = m_impl->sources[i];
        if (SOURCE.src == src && SOURCE.format == attrs.format && SOURCE.modifier == attrs.modifier && SOURCE.width == (uint64_t)attrs.size.x &&
            SOURCE.height == (uint64_t)attrs.size.y && SOURCE.stride == attrs.strides[0] && SOURCE.offset == attrs.offsets[0])
            return (int)i;
    }

    if (m_impl->sources.size() >= SImpl::MAXSOURCES) {
        bool   haveVictim = false;
        size_t victim     = 0;
        for (size_t i = 0; i < m_impl->sources.size(); ++i) {
            const auto& SOURCE = m_impl->sources[i];
            if (SOURCE.slotsUsing > 0)
                continue;
            if (!haveVictim || SOURCE.lastUse < m_impl->sources[victim].lastUse) {
                victim     = i;
                haveVictim = true;
            }
        }
        if (!haveVictim) {
            log(AQ_LOG_ERROR, "drm: MSC: the source import cache is full and every entry is still in flight");
            return -1;
        }
        m_impl->sources[victim].destroy(m_impl->device);
        m_impl->sources.erase(m_impl->sources.begin() + (long)victim);
    }

    VkSubresourceLayout                           plane        = {.offset = attrs.offsets[0], .rowPitch = attrs.strides[0]};
    VkImageDrmFormatModifierExplicitCreateInfoEXT modifierInfo = {.sType                       = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
                                                                  .drmFormatModifier           = attrs.modifier,
                                                                  .drmFormatModifierPlaneCount = 1,
                                                                  .pPlaneLayouts               = &plane};
    VkExternalMemoryImageCreateInfo               external     = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, .pNext = &modifierInfo, .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
    VkImageCreateInfo imgInfo = {.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                                 .pNext         = &external,
                                 .imageType     = VK_IMAGE_TYPE_2D,
                                 .format        = format,
                                 .extent        = {(uint32_t)attrs.size.x, (uint32_t)attrs.size.y, 1},
                                 .mipLevels     = 1,
                                 .arrayLayers   = 1,
                                 .samples       = VK_SAMPLE_COUNT_1_BIT,
                                 .tiling        = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
                                 .usage         = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | (m_impl->scanGuard ? (VkImageUsageFlags)VK_IMAGE_USAGE_SAMPLED_BIT : 0u),
                                 .sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
                                 .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    VkImage           image   = VK_NULL_HANDLE;
    if (!checkResult(vkCreateImage(m_impl->device, &imgInfo, nullptr, &image), "importing a source image"))
        return -1;

    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(m_impl->device, image, &req);
    VkMemoryFdPropertiesKHR fdProps = {.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
    if (!m_impl->getMemoryFdProps ||
        !checkResult(m_impl->getMemoryFdProps(m_impl->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, attrs.fds[0], &fdProps), "querying the source dma-buf")) {
        if (image)
            vkDestroyImage(m_impl->device, image, nullptr);
        return -1;
    }

    const auto&    mem     = m_impl->memProps;
    const uint32_t allowed = req.memoryTypeBits & fdProps.memoryTypeBits;
    VkDeviceMemory srcMem  = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < mem.memoryTypeCount && !srcMem; ++i) {
        if (!(allowed & (1u << i)))
            continue;
        const int IMPORTFD = dup(attrs.fds[0]);
        if (IMPORTFD < 0)
            continue;
        VkImportMemoryFdInfoKHR       import = {.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, .fd = IMPORTFD};
        VkMemoryDedicatedAllocateInfo dedicated  = {.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, .pNext = &import, .image = image};
        VkMemoryAllocateInfo          alloc      = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &dedicated, .allocationSize = req.size, .memoryTypeIndex = i};
        const VkResult                ALLOCSTATE = vkAllocateMemory(m_impl->device, &alloc, nullptr, &srcMem);
        if (ALLOCSTATE != VK_SUCCESS) {
            close(IMPORTFD);
            srcMem = VK_NULL_HANDLE;
            if (ALLOCSTATE == VK_ERROR_DEVICE_LOST) {
                checkResult(ALLOCSTATE, "importing the source dma-buf");
                vkDestroyImage(m_impl->device, image, nullptr);
                return -1;
            }
            continue;
        }
    }
    if (!srcMem || !checkResult(vkBindImageMemory(m_impl->device, image, srcMem, 0), "binding the source image")) {
        if (srcMem)
            vkFreeMemory(m_impl->device, srcMem, nullptr);
        vkDestroyImage(m_impl->device, image, nullptr);
        return -1;
    }

    VkImageView view = VK_NULL_HANDLE;
    if (m_impl->scanGuard) {
        VkImageViewCreateInfo viewInfo = {.sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                                          .image            = image,
                                          .viewType         = VK_IMAGE_VIEW_TYPE_2D,
                                          .format           = format,
                                          .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        if (!checkResult(vkCreateImageView(m_impl->device, &viewInfo, nullptr, &view), "creating the source view")) {
            vkDestroyImage(m_impl->device, image, nullptr);
            vkFreeMemory(m_impl->device, srcMem, nullptr);
            return -1;
        }
    }

    SImpl::SSource SOURCE;
    SOURCE.src      = src;
    SOURCE.image    = image;
    SOURCE.view     = view;
    SOURCE.memory   = srcMem;
    SOURCE.format   = attrs.format;
    SOURCE.modifier = attrs.modifier;
    SOURCE.width    = (uint64_t)attrs.size.x;
    SOURCE.height   = (uint64_t)attrs.size.y;
    SOURCE.stride   = attrs.strides[0];
    SOURCE.offset   = attrs.offsets[0];
    SOURCE.id       = ++m_impl->sourceCounter;
    m_impl->sources.emplace_back(std::move(SOURCE));
    return (int)(m_impl->sources.size() - 1);
}

void CMSCTransfer::evictIdleSources() {
    std::erase_if(m_impl->sources, [this](auto& SOURCE) {
        if (SOURCE.slotsUsing > 0 || SOURCE.src.valid())
            return false;
        SOURCE.destroy(m_impl->device);
        return true;
    });
}

bool CMSCTransfer::checkResult(VkResult result, const char* what) {
    if (result != VK_SUCCESS && result != VK_TIMEOUT)
        fprintf(stderr, "MSC: %s failed: VkResult %d\n", what, (int)result);
    if (result == VK_SUCCESS)
        return true;

    log(AQ_LOG_ERROR, std::format("drm: MSC: {} failed (VkResult {})", what, (int)result));
    if (result == VK_ERROR_DEVICE_LOST) {
        m_bad = true;
        log(AQ_LOG_ERROR, "drm: MSC: the compose device was lost, the copy engine will be rebuilt");
    }
    return false;
}

uint64_t CMSCTransfer::copyCount() const {
    return m_impl ? m_impl->copies : 0;
}

bool CMSCTransfer::ensureHostBuffer(VkBuffer& buf, VkDeviceMemory& mem, void*& ptr, VkDeviceSize bytes, VkDeviceSize& have) {
    if (buf && ptr && have >= bytes)
        return true;

    const VkDevice DEV       = m_impl->device;
    m_impl->scanDescDirty    = true;
    m_impl->boundStorageView = VK_NULL_HANDLE;
    have                     = 0;
    ptr                      = nullptr;
    if (buf) {
        vkDestroyBuffer(DEV, buf, nullptr);
        buf = VK_NULL_HANDLE;
    }
    if (mem) {
        vkFreeMemory(DEV, mem, nullptr);
        mem = VK_NULL_HANDLE;
    }

    const auto fail = [&]() {
        if (buf) {
            vkDestroyBuffer(DEV, buf, nullptr);
            buf = VK_NULL_HANDLE;
        }
        if (mem) {
            vkFreeMemory(DEV, mem, nullptr);
            mem = VK_NULL_HANDLE;
        }
        ptr  = nullptr;
        have = 0;
        return false;
    };

    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    if (vkCreateBuffer(DEV, &bi, nullptr, &buf) != VK_SUCCESS)
        return fail();
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(DEV, buf, &req);
    const uint32_t TYPE = mscHostMemoryType(m_impl->memProps, req.memoryTypeBits);
    if (TYPE == UINT32_MAX)
        return fail();
    VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = TYPE};
    if (vkAllocateMemory(DEV, &ai, nullptr, &mem) != VK_SUCCESS || vkBindBufferMemory(DEV, buf, mem, 0) != VK_SUCCESS)
        return fail();
    if (vkMapMemory(DEV, mem, 0, VK_WHOLE_SIZE, 0, &ptr) != VK_SUCCESS)
        return fail();
    have = bytes;
    return true;
}

void CMSCTransfer::scanDestroy() {
    const VkDevice DEV = m_impl->device;
    if (!DEV)
        return;

    if (m_impl->scanPipe8) {
        vkDestroyPipeline(DEV, m_impl->scanPipe8, nullptr);
        m_impl->scanPipe8 = VK_NULL_HANDLE;
    }
    if (m_impl->scanPipe10) {
        vkDestroyPipeline(DEV, m_impl->scanPipe10, nullptr);
        m_impl->scanPipe10 = VK_NULL_HANDLE;
    }
    if (m_impl->scanLayout) {
        vkDestroyPipelineLayout(DEV, m_impl->scanLayout, nullptr);
        m_impl->scanLayout = VK_NULL_HANDLE;
    }
    if (m_impl->scanDPool) {
        vkDestroyDescriptorPool(DEV, m_impl->scanDPool, nullptr);
        m_impl->scanDPool        = VK_NULL_HANDLE;
        m_impl->scanDS           = VK_NULL_HANDLE;
        m_impl->scanDescDirty    = true;
        m_impl->boundStorageView = VK_NULL_HANDLE;
    }
    if (m_impl->scanDSL) {
        vkDestroyDescriptorSetLayout(DEV, m_impl->scanDSL, nullptr);
        m_impl->scanDSL = VK_NULL_HANDLE;
    }
    if (m_impl->scanSampler) {
        vkDestroySampler(DEV, m_impl->scanSampler, nullptr);
        m_impl->scanSampler = VK_NULL_HANDLE;
    }
    if (m_impl->scanPool) {
        vkDestroyCommandPool(DEV, m_impl->scanPool, nullptr);
        m_impl->scanPool = VK_NULL_HANDLE;
        m_impl->scanCmd  = VK_NULL_HANDLE;
    }
    if (m_impl->scanFence) {
        vkDestroyFence(DEV, m_impl->scanFence, nullptr);
        m_impl->scanFence = VK_NULL_HANDLE;
    }
    if (m_impl->scanIncoming) {
        vkDestroySemaphore(DEV, m_impl->scanIncoming, nullptr);
        m_impl->scanIncoming = VK_NULL_HANDLE;
    }
    if (m_impl->scanQPool) {
        vkDestroyQueryPool(DEV, m_impl->scanQPool, nullptr);
        m_impl->scanQPool = VK_NULL_HANDLE;
    }

    for (auto& OUT : m_impl->outputStates)
        OUT.destroy(DEV);
    m_impl->outputStates.clear();
    m_impl->boundStorageView = VK_NULL_HANDLE;

    for (VkBuffer* B : {&m_impl->scanDirty, &m_impl->scanCands}) {
        if (*B) {
            vkDestroyBuffer(DEV, *B, nullptr);
            *B = VK_NULL_HANDLE;
        }
    }
    m_impl->scanDirtyPtr  = nullptr;
    m_impl->scanCandsPtr  = nullptr;
    m_impl->scanDirtySize = 0;
    m_impl->scanCandsSize = 0;
    if (m_impl->scanDirtyMem) {
        vkFreeMemory(DEV, m_impl->scanDirtyMem, nullptr);
        m_impl->scanDirtyMem = VK_NULL_HANDLE;
    }
    if (m_impl->scanCandsMem) {
        vkFreeMemory(DEV, m_impl->scanCandsMem, nullptr);
        m_impl->scanCandsMem = VK_NULL_HANDLE;
    }
}

bool CMSCTransfer::scanInit() {
    const VkDevice               DEV = m_impl->device;

    VkSamplerCreateInfo          samp = {.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                                         .magFilter    = VK_FILTER_NEAREST,
                                         .minFilter    = VK_FILTER_NEAREST,
                                         .mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                                         .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                         .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                         .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};

    VkDescriptorSetLayoutBinding bindings[4] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
    };
    VkDescriptorSetLayoutCreateInfo dsl   = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 4, .pBindings = bindings};
    VkPushConstantRange             range = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = 6 * sizeof(uint32_t)};
    VkPipelineLayoutCreateInfo      pl    = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &m_impl->scanDSL, .pushConstantRangeCount = 1, .pPushConstantRanges = &range};
    VkComputePipelineCreateInfo cp       = {.sType              = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                            .stage              = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .pName = "main"},
                                            .basePipelineHandle = VK_NULL_HANDLE,
                                            .basePipelineIndex  = -1};
    VkDescriptorPoolSize        sizes[3] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}};
    VkDescriptorPoolCreateInfo  dpi      = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 3, .pPoolSizes = sizes};
    VkDescriptorSetAllocateInfo dsai     = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorSetCount = 1, .pSetLayouts = &m_impl->scanDSL};
    VkCommandPoolCreateInfo     cpi      = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = m_impl->scanFamily};
    VkCommandBufferAllocateInfo cbai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkFenceCreateInfo           fci  = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkSemaphoreCreateInfo       sci  = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};

    bool                        OK = checkResult(vkCreateSampler(DEV, &samp, nullptr, &m_impl->scanSampler), "creating the grid scan sampler") &&
        checkResult(vkCreateDescriptorSetLayout(DEV, &dsl, nullptr, &m_impl->scanDSL), "creating the grid scan set layout") &&
        checkResult(vkCreatePipelineLayout(DEV, &pl, nullptr, &m_impl->scanLayout), "creating the grid scan pipeline layout") &&
        checkResult(vkCreateDescriptorPool(DEV, &dpi, nullptr, &m_impl->scanDPool), "creating the grid scan descriptor pool");
    dsai.descriptorPool = m_impl->scanDPool;
    OK                  = OK && checkResult(vkAllocateDescriptorSets(DEV, &dsai, &m_impl->scanDS), "allocating the grid scan descriptor set") &&
        checkResult(vkCreateCommandPool(DEV, &cpi, nullptr, &m_impl->scanPool), "creating the grid scan command pool");
    cbai.commandPool = m_impl->scanPool;
    OK               = OK && checkResult(vkAllocateCommandBuffers(DEV, &cbai, &m_impl->scanCmd), "allocating the grid scan command buffer") &&
        checkResult(vkCreateFence(DEV, &fci, nullptr, &m_impl->scanFence), "creating the grid scan fence") &&
        checkResult(vkCreateSemaphore(DEV, &sci, nullptr, &m_impl->scanIncoming), "creating the grid scan incoming semaphore");

    bool ok = OK;
    if (ok) {
        cp.layout        = m_impl->scanLayout;
        const auto BUILD = [&](const uint32_t* code, size_t bytes, VkPipeline& pipe, const char* what) {
            VkShaderModuleCreateInfo si  = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = bytes, .pCode = code};
            VkShaderModule           mod = VK_NULL_HANDLE;
            if (!checkResult(vkCreateShaderModule(DEV, &si, nullptr, &mod), what))
                return false;
            cp.stage.module   = mod;
            const bool PIPEOK = checkResult(vkCreateComputePipelines(DEV, VK_NULL_HANDLE, 1, &cp, nullptr, &pipe), what);
            vkDestroyShaderModule(DEV, mod, nullptr);
            return PIPEOK;
        };
        ok = BUILD(MSC_SCAN_GRID_SPIRV, sizeof(MSC_SCAN_GRID_SPIRV), m_impl->scanPipe8, "creating the grid scan pipeline") &&
            BUILD(MSC_SCAN_GRID_SPIRV_10, sizeof(MSC_SCAN_GRID_SPIRV_10), m_impl->scanPipe10, "creating the 10-bit grid scan pipeline");
    }
    if (ok && MSC_STATS_SECONDS > 0 && m_impl->timestampMask) {
        VkQueryPoolCreateInfo qi   = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2};
        const VkResult        POOL = vkCreateQueryPool(DEV, &qi, nullptr, &m_impl->scanQPool);
        if (POOL != VK_SUCCESS) {
            m_impl->scanQPool = VK_NULL_HANDLE;
            checkResult(POOL, "creating the scan timestamp pool");
            if (POOL == VK_ERROR_DEVICE_LOST)
                ok = false;
        }
    }
    if (!ok) {
        scanDestroy();
        return false;
    }
    return true;
}

bool CMSCTransfer::ensureBlink(SOutputScanState& outState, const Hyprutils::Math::CRegion& paint, uint32_t width, uint32_t height, uint32_t fourcc, VkImage srcImage,
                               VkImageView srcView, int waitFd, bool& waitedOnProducer) {
    if (!m_impl->scanPipe8 || !srcImage || !srcView)
        return false;

    const VkDevice DEV = m_impl->device;
    for (auto& s : m_impl->slots) {
        if (vkGetFenceStatus(DEV, s.fence) != VK_SUCCESS) {
            if (!checkResult(vkWaitForFences(DEV, 1, &s.fence, VK_TRUE, 100000000), "waiting for in-flight copies before updating the blink frame"))
                return false;
        }
    }

    if (!outState.blinkView || outState.blinkW != width || outState.blinkH != height || outState.blinkFourcc != fourcc) {
        m_impl->scanDescDirty    = true;
        m_impl->boundStorageView = VK_NULL_HANDLE;
        outState.destroyBlink(DEV);

        const bool        CONCURRENT       = m_impl->scanFamily != UINT32_MAX && m_impl->scanFamily != m_impl->queueFamily;
        const uint32_t    blinkFamilies[2] = {m_impl->queueFamily, m_impl->scanFamily};
        VkImageCreateInfo ci               = {.sType                 = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                                              .imageType             = VK_IMAGE_TYPE_2D,
                                              .format                = VK_FORMAT_R8G8B8A8_UNORM,
                                              .extent                = {width, height, 1},
                                              .mipLevels             = 1,
                                              .arrayLayers           = 1,
                                              .samples               = VK_SAMPLE_COUNT_1_BIT,
                                              .tiling                = VK_IMAGE_TILING_OPTIMAL,
                                              .usage                 = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                              .sharingMode           = CONCURRENT ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE,
                                              .queueFamilyIndexCount = CONCURRENT ? 2u : 0u,
                                              .pQueueFamilyIndices   = CONCURRENT ? blinkFamilies : nullptr,
                                              .initialLayout         = VK_IMAGE_LAYOUT_UNDEFINED};
        if (!checkResult(vkCreateImage(DEV, &ci, nullptr, &outState.blinkImage), "creating the blink frame"))
            return false;

        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(DEV, outState.blinkImage, &req);
        uint32_t type = UINT32_MAX;
        for (uint32_t i = 0; i < m_impl->memProps.memoryTypeCount; ++i) {
            const auto FLAGS = m_impl->memProps.memoryTypes[i].propertyFlags;
            if ((req.memoryTypeBits & (1u << i)) && (FLAGS & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && !(FLAGS & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
                type = i;
                break;
            }
        }
        if (type == UINT32_MAX) {
            log(AQ_LOG_ERROR, "drm: MSC: no device-local memory for the blink frame");
            outState.destroyBlink(DEV);
            return false;
        }
        VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = type};
        if (!checkResult(vkAllocateMemory(DEV, &ai, nullptr, &outState.blinkMem), "allocating the blink frame") ||
            !checkResult(vkBindImageMemory(DEV, outState.blinkImage, outState.blinkMem, 0), "binding the blink frame")) {
            outState.destroyBlink(DEV);
            return false;
        }

        VkImageViewCreateInfo vi = {.sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                                    .image            = outState.blinkImage,
                                    .viewType         = VK_IMAGE_VIEW_TYPE_2D,
                                    .format           = VK_FORMAT_R8G8B8A8_UNORM,
                                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        if (!checkResult(vkCreateImageView(DEV, &vi, nullptr, &outState.blinkView), "creating the blink frame view")) {
            outState.destroyBlink(DEV);
            return false;
        }

        outState.blinkW      = width;
        outState.blinkH      = height;
        outState.blinkFourcc = fourcc;
    }

    if (paint.empty())
        return true;

    uint32_t blinkMode = 2u;
    switch (mscVkFormat(fourcc)) {
        case VK_FORMAT_B8G8R8A8_UNORM: blinkMode = 2u; break;
        case VK_FORMAT_R8G8B8A8_UNORM: blinkMode = 3u; break;
        case VK_FORMAT_A2R10G10B10_UNORM_PACK32: blinkMode = 4u; break;
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32: blinkMode = 5u; break;
        default: return false;
    }

    const uint32_t CELL = 16;
    const uint32_t COLS = (width + CELL - 1) / CELL;
    const uint32_t ROWS = (height + CELL - 1) / CELL;

    struct SCand {
        uint32_t cx, cy, cw, ch;
    };
    SCand                    cands[16] = {};
    uint32_t                 ncands = 0, total = 0;
    int                      cnt   = 0;
    const pixman_box32_t*    boxes = pixman_region32_rectangles(paint.pixman(), &cnt);
    Hyprutils::Math::CRegion cellRegion;
    m_impl->scratchBoxes.clear();
    m_impl->scratchBoxes.reserve((size_t)cnt);
    for (int i = 0; i < cnt; ++i) {
        const int32_t x0 = std::max<int32_t>(0, boxes[i].x1), y0 = std::max<int32_t>(0, boxes[i].y1);
        const int32_t x1 = std::min<int32_t>(boxes[i].x2, (int32_t)width), y1 = std::min<int32_t>(boxes[i].y2, (int32_t)height);
        if (x1 <= x0 || y1 <= y0)
            continue;
        const uint32_t CX = (uint32_t)x0 / CELL, CY = (uint32_t)y0 / CELL;
        const uint32_t CW = ((uint32_t)x1 - 1) / CELL - CX + 1, CH = ((uint32_t)y1 - 1) / CELL - CY + 1;
        m_impl->scratchBoxes.push_back({(int32_t)CX, (int32_t)CY, (int32_t)(CX + CW), (int32_t)(CY + CH)});
    }
    initRegionFromBoxes(cellRegion, m_impl->scratchBoxes);
    int                   cellCnt   = 0;
    const pixman_box32_t* cellBoxes = pixman_region32_rectangles(cellRegion.pixman(), &cellCnt);
    if (cellCnt > 16) {
        const pixman_box32_t* ext = pixman_region32_extents(cellRegion.pixman());
        if (ext->x2 > ext->x1 && ext->y2 > ext->y1)
            cands[ncands++] = {(uint32_t)ext->x1, (uint32_t)ext->y1, (uint32_t)(ext->x2 - ext->x1), (uint32_t)(ext->y2 - ext->y1)};
    } else {
        for (int i = 0; i < cellCnt; ++i)
            cands[ncands++] = {(uint32_t)cellBoxes[i].x1, (uint32_t)cellBoxes[i].y1, (uint32_t)(cellBoxes[i].x2 - cellBoxes[i].x1), (uint32_t)(cellBoxes[i].y2 - cellBoxes[i].y1)};
    }
    for (uint32_t i = 0; i < ncands; ++i)
        total += cands[i].cw * cands[i].ch;
    if (!total)
        return true;
    if (total > m_impl->maxScanWorkGroups) {
        log(AQ_LOG_DEBUG, "drm: MSC: the grid exceeds one dispatch; skipping the pass on this frame");
        return false;
    }

    const VkDeviceSize DIRTY = std::max<VkDeviceSize>((VkDeviceSize)COLS * (VkDeviceSize)ROWS, (VkDeviceSize)total) * sizeof(uint32_t);
    if (!ensureHostBuffer(m_impl->scanDirty, m_impl->scanDirtyMem, m_impl->scanDirtyPtr, DIRTY, m_impl->scanDirtySize))
        return false;
    if (!ensureHostBuffer(m_impl->scanCands, m_impl->scanCandsMem, m_impl->scanCandsPtr, sizeof(cands), m_impl->scanCandsSize))
        return false;

    bool gpuWait = false;
    if (waitFd >= 0 && !waitedOnProducer) {
        const int IMPORTFD = m_impl->importSemaphore ? dup(waitFd) : -1;
        if (IMPORTFD >= 0) {
            VkImportSemaphoreFdInfoKHR import = {.sType      = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
                                                 .semaphore  = m_impl->scanIncoming,
                                                 .flags      = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT,
                                                 .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
                                                 .fd         = IMPORTFD};
            gpuWait                           = m_impl->importSemaphore(DEV, &import) == VK_SUCCESS;
            if (!gpuWait)
                close(IMPORTFD);
        }
        if (!gpuWait) {
            struct pollfd p = {.fd = waitFd, .events = POLLIN};
            while (poll(&p, 1, 1000) == -1 && errno == EINTR) {}
            if (!(p.revents & POLLIN))
                return false;
            waitedOnProducer = true;
            ++m_impl->hostWaits;
        }
    }

    memcpy(m_impl->scanCandsPtr, cands, sizeof(cands));

    VkDescriptorImageInfo  srcInfo   = {.sampler = m_impl->scanSampler, .imageView = srcView, .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo  blinkInfo = {.imageView = outState.blinkView, .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorBufferInfo dirtyInfo = {.buffer = m_impl->scanDirty, .offset = 0, .range = m_impl->scanDirtySize};
    VkDescriptorBufferInfo candInfo  = {.buffer = m_impl->scanCands, .offset = 0, .range = sizeof(cands)};
    VkWriteDescriptorSet   writes[4] = {
        {.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet          = m_impl->scanDS,
         .dstBinding      = 0,
         .descriptorCount = 1,
         .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .pImageInfo      = &srcInfo},
        {.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet          = m_impl->scanDS,
         .dstBinding      = 1,
         .descriptorCount = 1,
         .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .pImageInfo      = &blinkInfo},
        {.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet          = m_impl->scanDS,
         .dstBinding      = 2,
         .descriptorCount = 1,
         .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo     = &dirtyInfo},
        {.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet          = m_impl->scanDS,
         .dstBinding      = 3,
         .descriptorCount = 1,
         .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo     = &candInfo},
    };
    vkUpdateDescriptorSets(DEV, 4, writes, 0, nullptr);
    m_impl->scanDescDirty    = false;
    m_impl->boundStorageView = outState.blinkView;

    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    if (!checkResult(vkResetCommandBuffer(m_impl->scanCmd, 0), "resetting the blink command buffer") ||
        !checkResult(vkBeginCommandBuffer(m_impl->scanCmd, &bi), "beginning the blink command buffer"))
        return false;

    // External dma-buf images preserve already-defined foreign memory when acquired with matching
    // GENERAL layouts on both sides of the QFOT pair (Vulkan spec resources.adoc & synchronization.adoc).
    VkImageMemoryBarrier acquires[2] = {
        {.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .srcAccessMask       = 0,
         .dstAccessMask       = VK_ACCESS_SHADER_READ_BIT,
         .oldLayout           = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout           = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
         .dstQueueFamilyIndex = m_impl->scanFamily,
         .image               = srcImage,
         .subresourceRange    = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        {.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .srcAccessMask       = 0,
         .dstAccessMask       = VK_ACCESS_SHADER_WRITE_BIT,
         .oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout           = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image               = outState.blinkImage,
         .subresourceRange    = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
    };
    vkCmdPipelineBarrier(m_impl->scanCmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 2, acquires);

    vkCmdBindPipeline(m_impl->scanCmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_impl->scanPipe8);
    vkCmdBindDescriptorSets(m_impl->scanCmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_impl->scanLayout, 0, 1, &m_impl->scanDS, 0, nullptr);
    const uint32_t push[6] = {CELL, COLS, ROWS, blinkMode, width, height};
    vkCmdPushConstants(m_impl->scanCmd, m_impl->scanLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push);
    vkCmdDispatch(m_impl->scanCmd, total, 1, 1);

    VkImageMemoryBarrier releases[2] = {
        {.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .srcAccessMask       = VK_ACCESS_SHADER_READ_BIT,
         .dstAccessMask       = 0,
         .oldLayout           = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout           = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = m_impl->scanFamily,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
         .image               = srcImage,
         .subresourceRange    = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        {.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .srcAccessMask       = VK_ACCESS_SHADER_WRITE_BIT,
         .dstAccessMask       = 0,
         .oldLayout           = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout           = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image               = outState.blinkImage,
         .subresourceRange    = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
    };
    vkCmdPipelineBarrier(m_impl->scanCmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 2, releases);

    if (!checkResult(vkEndCommandBuffer(m_impl->scanCmd), "ending the blink command buffer"))
        return false;

    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo         submit    = {.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                                      .waitSemaphoreCount = gpuWait ? 1u : 0u,
                                      .pWaitSemaphores    = gpuWait ? &m_impl->scanIncoming : nullptr,
                                      .pWaitDstStageMask  = gpuWait ? &waitStage : nullptr,
                                      .commandBufferCount = 1,
                                      .pCommandBuffers    = &m_impl->scanCmd};
    if (!checkResult(vkQueueSubmit(m_impl->scanQueue, 1, &submit, m_impl->scanFence), "submitting the blink pass"))
        return false;
    const VkResult BLINKWAIT = vkWaitForFences(DEV, 1, &m_impl->scanFence, VK_TRUE, 100000000);
    if (BLINKWAIT != VK_SUCCESS) {
        const VkResult RETIRE = BLINKWAIT == VK_TIMEOUT ? vkWaitForFences(DEV, 1, &m_impl->scanFence, VK_TRUE, 1000000000) : BLINKWAIT;
        if (RETIRE != VK_SUCCESS) {
            checkResult(RETIRE, "waiting for the blink pass");
            m_bad = true;
            return false;
        }
        log(AQ_LOG_DEBUG, "drm: MSC: the blink pass was slow; skipping it for this frame");
    }
    if (!checkResult(vkResetFences(DEV, 1, &m_impl->scanFence), "resetting the blink fence")) {
        m_bad = true;
        return false;
    }
    if (gpuWait) {
        waitedOnProducer = true;
        ++m_impl->gpuWaits;
    }
    return true;
}

bool CMSCTransfer::scanRun(SOutputScanState& outState, const Hyprutils::Math::CRegion* hint, uint32_t width, uint32_t height, uint32_t fourcc, VkImage srcImage,
                           VkImageView srcView, int waitFd, bool& waitedOnProducer, std::vector<SMSCDamageRect>& out) {
    out.clear();
    const VkDevice DEV  = m_impl->device;
    const uint32_t CELL = m_impl->cellSize;
    const uint32_t COLS = (width + CELL - 1) / CELL;
    const uint32_t ROWS = (height + CELL - 1) / CELL;

    const VkFormat SHADOWFMT = mscShadowFormat(fourcc);
    if (SHADOWFMT == VK_FORMAT_UNDEFINED)
        return false;
    const bool TENBIT = SHADOWFMT == VK_FORMAT_R32_UINT;

    if (!outState.shadowView || outState.shadowW != width || outState.shadowH != height || outState.shadowFourcc != fourcc) {
        for (auto& s : m_impl->slots) {
            if (vkGetFenceStatus(DEV, s.fence) != VK_SUCCESS) {
                if (!checkResult(vkWaitForFences(DEV, 1, &s.fence, VK_TRUE, 100000000), "waiting for in-flight copies before resizing the damage shadow"))
                    return false;
            }
        }
        m_impl->scanDescDirty    = true;
        m_impl->boundStorageView = VK_NULL_HANDLE;
        outState.destroyShadow(DEV);

        VkImageCreateInfo ci = {.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                                .imageType     = VK_IMAGE_TYPE_2D,
                                .format        = SHADOWFMT,
                                .extent        = {width, height, 1},
                                .mipLevels     = 1,
                                .arrayLayers   = 1,
                                .samples       = VK_SAMPLE_COUNT_1_BIT,
                                .tiling        = VK_IMAGE_TILING_OPTIMAL,
                                .usage         = VK_IMAGE_USAGE_STORAGE_BIT,
                                .sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
                                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
        if (!checkResult(vkCreateImage(DEV, &ci, nullptr, &outState.shadow), "creating the damage shadow"))
            return false;

        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(DEV, outState.shadow, &req);
        uint32_t type = UINT32_MAX;
        for (uint32_t i = 0; i < m_impl->memProps.memoryTypeCount; ++i) {
            const auto FLAGS = m_impl->memProps.memoryTypes[i].propertyFlags;
            if ((req.memoryTypeBits & (1u << i)) && (FLAGS & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && !(FLAGS & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
                type = i;
                break;
            }
        }
        if (type == UINT32_MAX) {
            log(AQ_LOG_ERROR, "drm: MSC: no device-local memory for the damage shadow");
            outState.destroyShadow(DEV);
            return false;
        }
        VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = type};
        if (!checkResult(vkAllocateMemory(DEV, &ai, nullptr, &outState.shadowMem), "allocating the damage shadow") ||
            !checkResult(vkBindImageMemory(DEV, outState.shadow, outState.shadowMem, 0), "binding the damage shadow")) {
            outState.destroyShadow(DEV);
            return false;
        }

        VkImageViewCreateInfo vi = {.sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                                    .image            = outState.shadow,
                                    .viewType         = VK_IMAGE_VIEW_TYPE_2D,
                                    .format           = SHADOWFMT,
                                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        if (!checkResult(vkCreateImageView(DEV, &vi, nullptr, &outState.shadowView), "creating the damage shadow view")) {
            outState.destroyShadow(DEV);
            return false;
        }

        outState.shadowW      = width;
        outState.shadowH      = height;
        outState.shadowFourcc = fourcc;
        outState.shadowFresh  = true;
    }

    struct SCand {
        uint32_t cx, cy, cw, ch;
    };
    SCand    cands[16] = {};
    uint32_t ncands = 0, total = 0;
    if (!outState.shadowFresh && hint) {
        if (hint->empty())
            return true;
        int                      cnt   = 0;
        const pixman_box32_t*    boxes = pixman_region32_rectangles(hint->pixman(), &cnt);
        Hyprutils::Math::CRegion cellRegion;
        m_impl->scratchBoxes.clear();
        m_impl->scratchBoxes.reserve((size_t)cnt);
        for (int i = 0; i < cnt; ++i) {
            const int32_t x0 = std::max<int32_t>(0, boxes[i].x1), y0 = std::max<int32_t>(0, boxes[i].y1);
            const int32_t x1 = std::min<int32_t>(boxes[i].x2, (int32_t)width), y1 = std::min<int32_t>(boxes[i].y2, (int32_t)height);
            if (x1 <= x0 || y1 <= y0)
                continue;
            const uint32_t CX = (uint32_t)x0 / CELL, CY = (uint32_t)y0 / CELL;
            const uint32_t CW = ((uint32_t)x1 - 1) / CELL - CX + 1, CH = ((uint32_t)y1 - 1) / CELL - CY + 1;
            m_impl->scratchBoxes.push_back({(int32_t)CX, (int32_t)CY, (int32_t)(CX + CW), (int32_t)(CY + CH)});
        }
        initRegionFromBoxes(cellRegion, m_impl->scratchBoxes);
        int                   cellCnt   = 0;
        const pixman_box32_t* cellBoxes = pixman_region32_rectangles(cellRegion.pixman(), &cellCnt);
        if (cellCnt > 16) {
            const pixman_box32_t* ext = pixman_region32_extents(cellRegion.pixman());
            if (ext->x2 > ext->x1 && ext->y2 > ext->y1)
                cands[ncands++] = {(uint32_t)ext->x1, (uint32_t)ext->y1, (uint32_t)(ext->x2 - ext->x1), (uint32_t)(ext->y2 - ext->y1)};
        } else {
            for (int i = 0; i < cellCnt; ++i)
                cands[ncands++] = {(uint32_t)cellBoxes[i].x1, (uint32_t)cellBoxes[i].y1, (uint32_t)(cellBoxes[i].x2 - cellBoxes[i].x1),
                                   (uint32_t)(cellBoxes[i].y2 - cellBoxes[i].y1)};
        }
    } else
        cands[ncands++] = {0, 0, COLS, ROWS};
    for (uint32_t i = 0; i < ncands; ++i)
        total += cands[i].cw * cands[i].ch;
    if (!total)
        return true;
    if (total > m_impl->maxScanWorkGroups) {
        log(AQ_LOG_DEBUG, "drm: MSC: the grid exceeds one dispatch; skipping the pass on this frame");
        return false;
    }

    const VkDeviceSize DIRTY = std::max<VkDeviceSize>((VkDeviceSize)COLS * (VkDeviceSize)ROWS, (VkDeviceSize)total) * sizeof(uint32_t);
    if (!ensureHostBuffer(m_impl->scanDirty, m_impl->scanDirtyMem, m_impl->scanDirtyPtr, DIRTY, m_impl->scanDirtySize))
        return false;
    if (!ensureHostBuffer(m_impl->scanCands, m_impl->scanCandsMem, m_impl->scanCandsPtr, sizeof(cands), m_impl->scanCandsSize))
        return false;

    bool gpuWait = false;
    if (waitFd >= 0 && !waitedOnProducer) {
        const int IMPORTFD = m_impl->importSemaphore ? dup(waitFd) : -1;
        if (IMPORTFD >= 0) {
            VkImportSemaphoreFdInfoKHR import = {.sType      = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
                                                 .semaphore  = m_impl->scanIncoming,
                                                 .flags      = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT,
                                                 .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
                                                 .fd         = IMPORTFD};
            gpuWait                           = m_impl->importSemaphore(DEV, &import) == VK_SUCCESS;
            if (!gpuWait)
                close(IMPORTFD);
        }
        if (!gpuWait) {
            struct pollfd p = {.fd = waitFd, .events = POLLIN};
            while (poll(&p, 1, 1000) == -1 && errno == EINTR) {}
            if (!(p.revents & POLLIN))
                return false;
            waitedOnProducer = true;
            ++m_impl->hostWaits;
        }
    }

    memcpy(m_impl->scanCandsPtr, cands, sizeof(cands));

    VkDescriptorImageInfo  srcInfo    = {.sampler = m_impl->scanSampler, .imageView = srcView, .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo  shadowInfo = {.imageView = outState.shadowView, .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorBufferInfo dirtyInfo  = {.buffer = m_impl->scanDirty, .offset = 0, .range = m_impl->scanDirtySize};
    VkDescriptorBufferInfo candInfo   = {.buffer = m_impl->scanCands, .offset = 0, .range = sizeof(cands)};
    VkWriteDescriptorSet   writes[4]  = {
        {.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet          = m_impl->scanDS,
         .dstBinding      = 0,
         .descriptorCount = 1,
         .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .pImageInfo      = &srcInfo},
        {.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet          = m_impl->scanDS,
         .dstBinding      = 1,
         .descriptorCount = 1,
         .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .pImageInfo      = &shadowInfo},
        {.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet          = m_impl->scanDS,
         .dstBinding      = 2,
         .descriptorCount = 1,
         .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo     = &dirtyInfo},
        {.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet          = m_impl->scanDS,
         .dstBinding      = 3,
         .descriptorCount = 1,
         .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo     = &candInfo},
    };
    const bool UPDATE_ALL = m_impl->scanDescDirty || m_impl->boundStorageView != outState.shadowView;
    vkUpdateDescriptorSets(DEV, UPDATE_ALL ? 4u : 1u, writes, 0, nullptr);
    m_impl->scanDescDirty    = false;
    m_impl->boundStorageView = outState.shadowView;

    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    if (!checkResult(vkResetCommandBuffer(m_impl->scanCmd, 0), "resetting the grid scan command buffer") ||
        !checkResult(vkBeginCommandBuffer(m_impl->scanCmd, &bi), "beginning the grid scan command buffer"))
        return false;

    if (m_impl->scanQPool)
        vkCmdResetQueryPool(m_impl->scanCmd, m_impl->scanQPool, 0, 2);

    VkImageMemoryBarrier acquires[2] = {
        {.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .srcAccessMask       = 0,
         .dstAccessMask       = VK_ACCESS_SHADER_READ_BIT,
         .oldLayout           = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout           = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
         .dstQueueFamilyIndex = m_impl->scanFamily,
         .image               = srcImage,
         .subresourceRange    = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        {.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .srcAccessMask       = outState.shadowFresh ? 0u : (VkAccessFlags)VK_ACCESS_SHADER_WRITE_BIT,
         .dstAccessMask       = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
         .oldLayout           = outState.shadowFresh ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL,
         .newLayout           = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image               = outState.shadow,
         .subresourceRange    = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
    };
    vkCmdPipelineBarrier(m_impl->scanCmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr,
                         2, acquires);

    if (m_impl->scanQPool)
        vkCmdWriteTimestamp(m_impl->scanCmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, m_impl->scanQPool, 0);

    vkCmdBindPipeline(m_impl->scanCmd, VK_PIPELINE_BIND_POINT_COMPUTE, TENBIT ? m_impl->scanPipe10 : m_impl->scanPipe8);
    vkCmdBindDescriptorSets(m_impl->scanCmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_impl->scanLayout, 0, 1, &m_impl->scanDS, 0, nullptr);
    const uint32_t push[6] = {CELL, COLS, ROWS, outState.shadowFresh ? 1u : 0u, width, height};
    vkCmdPushConstants(m_impl->scanCmd, m_impl->scanLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push);
    vkCmdDispatch(m_impl->scanCmd, total, 1, 1);
    if (m_impl->scanQPool)
        vkCmdWriteTimestamp(m_impl->scanCmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, m_impl->scanQPool, 1);

    VkImageMemoryBarrier  release  = {.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                      .srcAccessMask       = VK_ACCESS_SHADER_READ_BIT,
                                      .dstAccessMask       = 0,
                                      .oldLayout           = VK_IMAGE_LAYOUT_GENERAL,
                                      .newLayout           = VK_IMAGE_LAYOUT_GENERAL,
                                      .srcQueueFamilyIndex = m_impl->scanFamily,
                                      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
                                      .image               = srcImage,
                                      .subresourceRange    = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkBufferMemoryBarrier dirtyOut = {.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                                      .srcAccessMask       = VK_ACCESS_SHADER_WRITE_BIT,
                                      .dstAccessMask       = VK_ACCESS_HOST_READ_BIT,
                                      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                      .buffer              = m_impl->scanDirty,
                                      .offset              = 0,
                                      .size                = (VkDeviceSize)total * sizeof(uint32_t)};
    vkCmdPipelineBarrier(m_impl->scanCmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &release);
    vkCmdPipelineBarrier(m_impl->scanCmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &dirtyOut, 0, nullptr);

    if (!checkResult(vkEndCommandBuffer(m_impl->scanCmd), "ending the grid scan command buffer"))
        return false;

    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo         submit    = {.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                                      .waitSemaphoreCount = gpuWait ? 1u : 0u,
                                      .pWaitSemaphores    = gpuWait ? &m_impl->scanIncoming : nullptr,
                                      .pWaitDstStageMask  = gpuWait ? &waitStage : nullptr,
                                      .commandBufferCount = 1,
                                      .pCommandBuffers    = &m_impl->scanCmd};
    const auto           BEGAN     = std::chrono::steady_clock::now();
    if (!checkResult(vkQueueSubmit(m_impl->scanQueue, 1, &submit, m_impl->scanFence), "submitting the grid scan"))
        return false;
    const VkResult SCANWAIT = vkWaitForFences(DEV, 1, &m_impl->scanFence, VK_TRUE, 100000000);
    if (SCANWAIT != VK_SUCCESS) {
        const VkResult RETIRE = SCANWAIT == VK_TIMEOUT ? vkWaitForFences(DEV, 1, &m_impl->scanFence, VK_TRUE, 1000000000) : SCANWAIT;
        if (RETIRE != VK_SUCCESS) {
            checkResult(RETIRE, "waiting for the grid scan");
            m_bad = true;
            return false;
        }
        log(AQ_LOG_DEBUG, "drm: MSC: the grid scan was slow; skipping it for this frame");
    }
    if (!checkResult(vkResetFences(DEV, 1, &m_impl->scanFence), "resetting the grid scan fence")) {
        m_bad = true;
        return false;
    }
    if (gpuWait) {
        waitedOnProducer = true;
        ++m_impl->gpuWaits;
    }

    m_impl->scanNs += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - BEGAN).count();
    if (m_impl->scanQPool) {
        uint64_t stamps[2] = {};
        if (vkGetQueryPoolResults(DEV, m_impl->scanQPool, 0, 2, sizeof(stamps), stamps, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
            m_impl->scanGpuNs += (uint64_t)((double)((stamps[1] - stamps[0]) & m_impl->timestampMask) * m_impl->timestampPeriod);
    }
    m_impl->scanFrames++;
    m_impl->scanCells += total;
    outState.shadowFresh = false;

    const uint32_t* DIRTYWORDS = static_cast<const uint32_t*>(m_impl->scanDirtyPtr);
    m_impl->scratchCells.clear();
    uint32_t dirtyCells = 0;
    uint32_t wgIdx      = 0;
    for (uint32_t i = 0; i < ncands; ++i) {
        if (!cands[i].cw || !cands[i].ch)
            continue;
        for (uint32_t y = 0; y < cands[i].ch; ++y) {
            for (uint32_t x = 0; x < cands[i].cw; ++x, ++wgIdx) {
                const uint32_t CX = cands[i].cx + x, CY = cands[i].cy + y;
                if (CX >= COLS || CY >= ROWS || !DIRTYWORDS[wgIdx])
                    continue;
                ++dirtyCells;
                const int32_t X0 = (int32_t)(CX * CELL), Y0 = (int32_t)(CY * CELL);
                const int32_t W = std::min<int32_t>((int32_t)CELL, (int32_t)width - X0), H = std::min<int32_t>((int32_t)CELL, (int32_t)height - Y0);
                m_impl->scratchCells.push_back({X0, Y0, W, H});
            }
        }
    }
    m_impl->scanDirtyCells += dirtyCells;
    out = mscMergeCells(m_impl->scratchCells, (uint32_t)MSC_MAX_COPY_REGIONS, width, height);
    return true;
}

bool CMSCTransfer::copy(SP<IBuffer> src, SP<IBuffer> dst, int waitFd, Hyprutils::OS::CFileDescriptor& outFence, const Hyprutils::Math::CRegion* damage, uintptr_t outputKey) {
    if (!good() || !src || !dst)
        return false;

    auto mscDst = static_cast<CMSCBuffer*>(dst.get());
    if (!mscDst->good())
        return false;

    const auto SRCDMA = src->dmabuf();
    if (!SRCDMA.success || SRCDMA.planes != 1 || SRCDMA.offsets[0] != 0)
        return false;

    const auto SRCFMT = mscVkFormat(SRCDMA.format);
    if (SRCFMT == VK_FORMAT_UNDEFINED)
        return false;

    if (mscVkFormat(mscDst->dmabuf().format) != SRCFMT) {
        log(AQ_LOG_ERROR, std::format("drm: MSC: source {:x} does not match the destination {:x}, refusing the copy", SRCDMA.format, mscDst->dmabuf().format));
        return false;
    }

    const uint32_t WIDTH     = (uint32_t)SRCDMA.size.x;
    const uint32_t HEIGHT    = (uint32_t)SRCDMA.size.y;
    const bool     SAMESIZE  = WIDTH == (uint32_t)mscDst->size.x && HEIGHT == (uint32_t)mscDst->size.y;
    const bool     ISCURSOR  = !damage && waitFd < 0 && WIDTH <= 256 && HEIGHT <= 256;
    const bool     TRACKABLE = SAMESIZE && !ISCURSOR;

    // Outlives the mutex guard so locking a weak destination peer never runs ~CMSCBuffer under lock.
    std::vector<SP<IBuffer>>    keepAlive;
    std::lock_guard<std::mutex> lock(m_impl->mutex);

    for (auto& s : m_impl->slots) {
        if (s.sourceId && vkGetFenceStatus(m_impl->device, s.fence) == VK_SUCCESS) {
            for (auto& SRC : m_impl->sources) {
                if (SRC.id == s.sourceId) {
                    SRC.slotsUsing--;
                    break;
                }
            }
            s.sourceId = 0;
        }
    }
    evictIdleSources();

    for (auto it = m_impl->outputStates.begin(); it != m_impl->outputStates.end();) {
        if (it->key != outputKey && !it->destinations.empty() && std::ranges::all_of(it->destinations, [](const auto& w) { return w.expired(); })) {
            if (it->blinkImage != VK_NULL_HANDLE || it->shadow != VK_NULL_HANDLE) {
                for (auto& s : m_impl->slots) {
                    if (vkGetFenceStatus(m_impl->device, s.fence) != VK_SUCCESS)
                        vkWaitForFences(m_impl->device, 1, &s.fence, VK_TRUE, 100000000);
                }
                m_impl->boundStorageView = VK_NULL_HANDLE;
                m_impl->scanDescDirty    = true;
            }
            it->destroy(m_impl->device);
            it = m_impl->outputStates.erase(it);
            continue;
        }
        ++it;
    }

    SOutputScanState* outStatePtr = nullptr;
    for (auto& entry : m_impl->outputStates) {
        if (entry.key == outputKey) {
            outStatePtr = &entry;
            break;
        }
    }
    if (!outStatePtr) {
        m_impl->outputStates.push_back(SOutputScanState{.key = outputKey});
        outStatePtr = &m_impl->outputStates.back();
    }
    SOutputScanState&        outState = *outStatePtr;

    Hyprutils::Math::CRegion tracked;
    if (TRACKABLE) {
        if (damage) {
            tracked.set(*damage);
            tracked.intersect(0, 0, (double)WIDTH, (double)HEIGHT);
        } else
            tracked.set(Hyprutils::Math::CRegion(0, 0, (double)WIDTH, (double)HEIGHT));
    }

    const uint64_t    FRAMEPIXELS      = (uint64_t)WIDTH * (uint64_t)HEIGHT;
    bool              waitedOnProducer = false;
    bool              scanSucceeded    = false;
    const EDamageMode MODE             = damageMode();

    if ((MODE == EDamageMode::CompositorGrid || MODE == EDamageMode::Grid) && TRACKABLE && trackDamage) {
        if (!outState.shadowView || outState.shadowW != WIDTH || outState.shadowH != HEIGHT || outState.shadowFourcc != SRCDMA.format) {
            outState.shadowFresh = true;
            outState.shadowStale.clear();
        }

        if (!mscDst->seeded() || (MODE == EDamageMode::CompositorGrid && !damage)) {
            outState.shadowFresh = true;
            outState.shadowStale.clear();
        } else if (MODE == EDamageMode::CompositorGrid && !outState.shadowFresh && damage) {
            if (tracked.empty()) {
                scanSucceeded = true;
            } else {
                Hyprutils::Math::CRegion combinedHint = tracked;
                if (!outState.shadowStale.empty())
                    combinedHint.add(outState.shadowStale);

                if (regionPixelArea(combinedHint) <= FRAMEPIXELS / MSC_SCAN_FLOOR_DIVISOR) {
                    outState.shadowStale.add(tracked);
                    scanSucceeded = true;
                } else {
                    const int SRCID = acquireSource(src, SRCDMA, SRCFMT);
                    if (SRCID >= 0 && (size_t)SRCID < m_impl->sources.size()) {
                        const uint64_t TARGETID = m_impl->sources[SRCID].id;
                        bool           idle     = true;
                        for (auto& s : m_impl->slots) {
                            if (s.sourceId == TARGETID) {
                                if (!checkResult(vkWaitForFences(m_impl->device, 1, &s.fence, VK_TRUE, 100000000), "waiting for an in-flight copy of the same source")) {
                                    idle = false;
                                    break;
                                }
                                m_impl->sources[SRCID].slotsUsing--;
                                s.sourceId = 0;
                            }
                        }
                        if (idle &&
                            scanRun(outState, &combinedHint, WIDTH, HEIGHT, SRCDMA.format, m_impl->sources[SRCID].image, m_impl->sources[SRCID].view, waitFd, waitedOnProducer,
                                    m_impl->scratchScanned)) {
                            scanSucceeded = true;
                            initRegionFromDamageRects(tracked, m_impl->scratchScanned, m_impl->scratchBoxes);
                            if (!outState.shadowStale.empty()) {
                                tracked.add(outState.shadowStale);
                                outState.shadowStale.clear();
                            }
                        } else {
                            outState.shadowFresh = true;
                            outState.shadowStale.clear();
                        }
                    } else {
                        outState.shadowFresh = true;
                        outState.shadowStale.clear();
                    }
                }
            }
        } else {
            const bool WAS_FRESH = outState.shadowFresh;
            const int  SRCID     = acquireSource(src, SRCDMA, SRCFMT);
            if (SRCID >= 0 && (size_t)SRCID < m_impl->sources.size()) {
                const uint64_t TARGETID = m_impl->sources[SRCID].id;
                bool           idle     = true;
                for (auto& s : m_impl->slots) {
                    if (s.sourceId == TARGETID) {
                        if (!checkResult(vkWaitForFences(m_impl->device, 1, &s.fence, VK_TRUE, 100000000), "waiting for an in-flight copy of the same source")) {
                            idle = false;
                            break;
                        }
                        m_impl->sources[SRCID].slotsUsing--;
                        s.sourceId = 0;
                    }
                }
                if (idle &&
                    scanRun(outState, MODE == EDamageMode::Grid ? nullptr : damage, WIDTH, HEIGHT, SRCDMA.format, m_impl->sources[SRCID].image, m_impl->sources[SRCID].view, waitFd,
                            waitedOnProducer, m_impl->scratchScanned)) {
                    scanSucceeded = true;
                    if (!WAS_FRESH || MODE == EDamageMode::Grid)
                        initRegionFromDamageRects(tracked, m_impl->scratchScanned, m_impl->scratchBoxes);
                    if (!outState.shadowStale.empty()) {
                        tracked.add(outState.shadowStale);
                        outState.shadowStale.clear();
                    }
                } else {
                    outState.shadowFresh = true;
                    outState.shadowStale.clear();
                }
            } else {
                outState.shadowFresh = true;
                outState.shadowStale.clear();
            }
        }
    }

    Hyprutils::Math::CRegion paint;
    if (m_impl->blinkEnabled && TRACKABLE)
        paint.set(tracked);

    if (trackDamage && TRACKABLE) {
        bool known = false;
        keepAlive.reserve(outState.destinations.size());
        for (auto it = outState.destinations.begin(); it != outState.destinations.end();) {
            auto locked = it->lock();
            if (!locked) {
                it = outState.destinations.erase(it);
                continue;
            }
            if (locked.get() == dst.get())
                known = true;
            keepAlive.emplace_back(std::move(locked));
            ++it;
        }
        if (!known) {
            outState.destinations.emplace_back(dst);
            keepAlive.emplace_back(dst);
        }

        const Hyprutils::Math::Vector2D FRAMESIZE{(double)WIDTH, (double)HEIGHT};
        for (auto& BUF : keepAlive)
            if (BUF && BUF->size == FRAMESIZE)
                static_cast<CMSCBuffer*>(BUF.get())->accumulateDamage(tracked);

        if (m_impl->blinkEnabled && !mscDst->m_tintedSet.empty())
            mscDst->accumulateDamage(mscDst->m_tintedSet);
    }

    Hyprutils::Math::CRegion pending = mscDst->pendingDamage();
    pending.intersect(0, 0, (double)WIDTH, (double)HEIGHT);

    int                   damageRectCount = 0;
    const pixman_box32_t* DAMAGE          = pixman_region32_rectangles(pending.pixman(), &damageRectCount);

    const size_t          MAXREGIONS = MSC_MAX_COPY_REGIONS;
    if (damageRectCount > (int)MAXREGIONS) {
        m_impl->scratchStrips.clear();
        m_impl->scratchStrips.reserve((size_t)damageRectCount);
        for (int i = 0; i < damageRectCount; ++i)
            m_impl->scratchStrips.push_back({DAMAGE[i].x1, DAMAGE[i].y1, DAMAGE[i].x2 - DAMAGE[i].x1, DAMAGE[i].y2 - DAMAGE[i].y1});
        const auto MERGED = mscMergeCells(m_impl->scratchStrips, (uint32_t)MAXREGIONS, WIDTH, HEIGHT);
        initRegionFromDamageRects(pending, MERGED, m_impl->scratchBoxes);
        DAMAGE = pixman_region32_rectangles(pending.pixman(), &damageRectCount);
    }

    uint64_t damageArea = 0;
    for (int i = 0; i < damageRectCount; ++i)
        damageArea += (uint64_t)(DAMAGE[i].x2 - DAMAGE[i].x1) * (uint64_t)(DAMAGE[i].y2 - DAMAGE[i].y1);

    enum class EFullReason : uint8_t {
        None,
        NoTracking,
        SizeMismatch,
        Unseeded,
        NoDamage,
        ManyRects,
        MuchArea
    };
    EFullReason fullReason = EFullReason::None;

    const bool  HAVE_DAMAGE = damage != nullptr || (MODE == EDamageMode::Grid && scanSucceeded);
    const bool  TRACKED     = trackDamage && TRACKABLE && mscDst->seeded() && HAVE_DAMAGE;
    if (TRACKED) {
        m_impl->damageTrackedFrames++;
        m_impl->damageOwedPixels += damageArea;
        m_impl->damageTrackedFramePixels += FRAMEPIXELS;
    }

    const uint64_t EFFECTIVE_AREA = damageArea + (uint64_t)std::max(0, damageRectCount) * MSC_REGION_EQUIV_PIXELS;

    ECopyMode      mode;
    if (!trackDamage) {
        mode       = ECopyMode::Full;
        fullReason = EFullReason::NoTracking;
    } else if (!TRACKABLE) {
        mode       = ECopyMode::Full;
        fullReason = EFullReason::SizeMismatch;
    } else if (!mscDst->seeded()) {
        mode       = ECopyMode::Full;
        fullReason = EFullReason::Unseeded;
    } else if (!HAVE_DAMAGE) {
        mode       = ECopyMode::Full;
        fullReason = EFullReason::NoDamage;
    } else if (pending.empty())
        mode = ECopyMode::Skip;
    else if (damageRectCount > (int)MAXREGIONS) {
        mode       = ECopyMode::Full;
        fullReason = EFullReason::ManyRects;
    } else if ((double)EFFECTIVE_AREA > MSC_DAMAGE_FULL_FRACTION * (double)FRAMEPIXELS) {
        mode       = ECopyMode::Full;
        fullReason = EFullReason::MuchArea;
    } else
        mode = ECopyMode::Partial;

    const auto ACCOUNT = [&](ECopyMode taken, size_t rects) {
        const uint64_t MOVED = taken == ECopyMode::Full ? FRAMEPIXELS : damageArea;
        m_impl->damageFramePixels += FRAMEPIXELS;
        m_impl->damagePixels += MOVED;
        m_impl->damageRects += rects;
        if (TRACKED)
            m_impl->damageTrackedMovedPixels += MOVED;

        if (taken == ECopyMode::Full) {
            m_impl->damageFull++;
            switch (fullReason) {
                case EFullReason::NoTracking: m_impl->damageFullNoTracking++; break;
                case EFullReason::SizeMismatch: m_impl->damageFullSizeMismatch++; break;
                case EFullReason::Unseeded: m_impl->damageFullUnseeded++; break;
                case EFullReason::NoDamage: m_impl->damageFullNoDamage++; break;
                case EFullReason::ManyRects: m_impl->damageFullManyRects++; break;
                case EFullReason::MuchArea: m_impl->damageFullMuchArea++; break;
                case EFullReason::None: break;
            }
        } else if (taken == ECopyMode::Partial)
            m_impl->damagePartial++;
        else
            m_impl->damageSkipped++;

        m_impl->damageBuckets[damageBucket(FRAMEPIXELS ? (double)MOVED / (double)FRAMEPIXELS : 0.0)]++;

        if (MSC_STATS_SECONDS > 0) {
            const auto NOW = std::chrono::steady_clock::now();
            if (NOW - m_impl->lastStats >= std::chrono::seconds(MSC_STATS_SECONDS)) {
                m_impl->lastStats = NOW;
                logStats();
            }
        }
    };

    if (mode == ECopyMode::Skip) {
        if (mscDst->m_lastCopySeq != 0 && mscDst->m_lastSlot < 3) {
            auto& LAST = m_impl->slots[mscDst->m_lastSlot];
            if (LAST.submitSeq == mscDst->m_lastCopySeq && vkGetFenceStatus(m_impl->device, LAST.fence) != VK_SUCCESS) {
                const VkResult WAITSTATE = vkWaitForFences(m_impl->device, 1, &LAST.fence, VK_TRUE, 1000000000);
                if (WAITSTATE != VK_SUCCESS) {
                    checkResult(WAITSTATE, "waiting for an in-flight copy on a skipped destination");
                    m_bad = true;
                    return false;
                }
            }
            mscDst->m_lastCopySeq = 0;
        }
        ACCOUNT(mode, 0);
        mscDst->markSynced();
        return true;
    }

    const size_t SLOTIDX = m_impl->nextSlot;
    auto&        SLOT    = m_impl->slots[SLOTIDX];
    m_impl->nextSlot     = (SLOTIDX + 1) % 3;
    if (vkGetFenceStatus(m_impl->device, SLOT.fence) != VK_SUCCESS) {
        ++m_impl->slotWaits;
        const VkResult WAITSTATE = vkWaitForFences(m_impl->device, 1, &SLOT.fence, VK_TRUE, 1000000000);
        if (WAITSTATE != VK_SUCCESS) {
            m_bad = true;
            if (WAITSTATE == VK_ERROR_DEVICE_LOST)
                log(AQ_LOG_ERROR, "drm: MSC: the compose device was lost, the copy engine will be rebuilt");
            else
                log(AQ_LOG_ERROR, std::format("drm: MSC: a copy slot never signalled (VkResult {}), the copy engine will be rebuilt", (int)WAITSTATE));
            return false;
        }
    }

    if (SLOT.sourceId) {
        for (auto& SOURCE : m_impl->sources) {
            if (SOURCE.id == SLOT.sourceId) {
                SOURCE.slotsUsing--;
                break;
            }
        }
        SLOT.sourceId = 0;
    }
    evictIdleSources();

    const int SOURCEINDEX = acquireSource(src, SRCDMA, SRCFMT);
    if (SOURCEINDEX < 0)
        return false;
    auto&      SOURCE = m_impl->sources[(size_t)SOURCEINDEX];

    const bool BLINKREADY =
        m_impl->blinkEnabled && TRACKABLE && (paint.empty() || ensureBlink(outState, paint, WIDTH, HEIGHT, SRCDMA.format, SOURCE.image, SOURCE.view, waitFd, waitedOnProducer));

    bool gpuWait = false;
    if (waitFd >= 0 && !waitedOnProducer) {
        const int IMPORTFD = m_impl->importSemaphore ? dup(waitFd) : -1;
        if (IMPORTFD >= 0) {
            VkImportSemaphoreFdInfoKHR import = {.sType      = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
                                                 .semaphore  = SLOT.incoming,
                                                 .flags      = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT,
                                                 .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
                                                 .fd         = IMPORTFD};
            gpuWait                           = m_impl->importSemaphore(m_impl->device, &import) == VK_SUCCESS;
            if (!gpuWait)
                close(IMPORTFD);
        }

        static bool loggedGpuWait = false, loggedHostWait = false;
        if (gpuWait && !loggedGpuWait) {
            loggedGpuWait = true;
            log(AQ_LOG_DEBUG, "drm: MSC: the incoming fence is waited on the GPU, not on the host");
        } else if (!gpuWait && !loggedHostWait) {
            loggedHostWait = true;
            log(AQ_LOG_DEBUG, "drm: MSC: the incoming fence could not be imported, waiting on the host");
        }

        if (!gpuWait) {
            struct pollfd p = {.fd = waitFd, .events = POLLIN};
            while (poll(&p, 1, 1000) == -1 && errno == EINTR) {}
            if (!(p.revents & POLLIN))
                return false;
        }
    }

    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    if (!checkResult(vkResetCommandBuffer(SLOT.command, 0), "resetting a copy command buffer") ||
        !checkResult(vkBeginCommandBuffer(SLOT.command, &begin), "beginning a copy command buffer"))
        return false;

    VkImageMemoryBarrier acquire = {.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                    .dstAccessMask       = VK_ACCESS_TRANSFER_READ_BIT,
                                    .oldLayout           = VK_IMAGE_LAYOUT_GENERAL,
                                    .newLayout           = VK_IMAGE_LAYOUT_GENERAL,
                                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
                                    .dstQueueFamilyIndex = m_impl->queueFamily,
                                    .image               = SOURCE.image,
                                    .subresourceRange    = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(SLOT.command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &acquire);

    auto& REGIONS = m_impl->scratchRegions;
    REGIONS.clear();
    REGIONS.reserve(mode == ECopyMode::Full ? 1 : (size_t)damageRectCount);
    if (mode == ECopyMode::Full) {
        REGIONS.push_back({.bufferOffset      = 0,
                           .bufferRowLength   = mscDst->storage().stride / 4,
                           .bufferImageHeight = HEIGHT,
                           .imageSubresource  = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                           .imageExtent       = {WIDTH, HEIGHT, 1}});
    } else {
        for (int i = 0; i < damageRectCount; ++i) {
            const auto& BOX = DAMAGE[i];
            REGIONS.push_back({.bufferOffset      = (VkDeviceSize)BOX.y1 * mscDst->storage().stride + (VkDeviceSize)BOX.x1 * 4,
                               .bufferRowLength   = mscDst->storage().stride / 4,
                               .bufferImageHeight = HEIGHT,
                               .imageSubresource  = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                               .imageOffset       = {(int32_t)BOX.x1, (int32_t)BOX.y1, 0},
                               .imageExtent       = {(uint32_t)(BOX.x2 - BOX.x1), (uint32_t)(BOX.y2 - BOX.y1), 1}});
        }
    }
    vkCmdCopyImageToBuffer(SLOT.command, SOURCE.image, VK_IMAGE_LAYOUT_GENERAL, mscDst->storage().buffer, (uint32_t)REGIONS.size(), REGIONS.data());

    if (BLINKREADY) {
        if (!paint.empty()) {
            int                   paintRects = 0;
            const pixman_box32_t* PAINT      = pixman_region32_rectangles(paint.pixman(), &paintRects);
            auto&                 TINTED     = m_impl->scratchTinted;
            TINTED.clear();
            TINTED.reserve((size_t)paintRects);
            for (int i = 0; i < paintRects; ++i) {
                const int32_t X0 = std::max<int32_t>(0, PAINT[i].x1), Y0 = std::max<int32_t>(0, PAINT[i].y1);
                const int32_t X1 = std::min<int32_t>(PAINT[i].x2, (int32_t)WIDTH), Y1 = std::min<int32_t>(PAINT[i].y2, (int32_t)HEIGHT);
                if (X1 <= X0 || Y1 <= Y0)
                    continue;
                TINTED.push_back({.bufferOffset      = (VkDeviceSize)Y0 * mscDst->storage().stride + (VkDeviceSize)X0 * 4,
                                  .bufferRowLength   = mscDst->storage().stride / 4,
                                  .bufferImageHeight = HEIGHT,
                                  .imageSubresource  = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                  .imageOffset       = {X0, Y0, 0},
                                  .imageExtent       = {(uint32_t)(X1 - X0), (uint32_t)(Y1 - Y0), 1}});
            }
            if (!TINTED.empty()) {
                VkBufferMemoryBarrier tintBarrier  = {.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                                                      .srcAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT,
                                                      .dstAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT,
                                                      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                                      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                                      .buffer              = mscDst->storage().buffer,
                                                      .offset              = 0,
                                                      .size                = VK_WHOLE_SIZE};
                VkImageMemoryBarrier  blinkAcquire = {.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                                      .srcAccessMask       = 0,
                                                      .dstAccessMask       = VK_ACCESS_TRANSFER_READ_BIT,
                                                      .oldLayout           = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                      .newLayout           = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                                      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                                      .image               = outState.blinkImage,
                                                      .subresourceRange    = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                vkCmdPipelineBarrier(SLOT.command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1,
                                     &tintBarrier, 1, &blinkAcquire);
                vkCmdCopyImageToBuffer(SLOT.command, outState.blinkImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, mscDst->storage().buffer, (uint32_t)TINTED.size(), TINTED.data());
            }
        }
        mscDst->m_tintedSet = paint;
    }

    VkImageMemoryBarrier release = {.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                    .srcAccessMask       = VK_ACCESS_TRANSFER_READ_BIT,
                                    .oldLayout           = VK_IMAGE_LAYOUT_GENERAL,
                                    .newLayout           = VK_IMAGE_LAYOUT_GENERAL,
                                    .srcQueueFamilyIndex = m_impl->queueFamily,
                                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
                                    .image               = SOURCE.image,
                                    .subresourceRange    = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(SLOT.command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &release);
    if (!checkResult(vkEndCommandBuffer(SLOT.command), "ending a copy command buffer"))
        return false;

    VkSemaphore          WAITSEM    = SLOT.incoming;
    VkPipelineStageFlags WAITSTAGE  = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo         submit     = {.sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                                       .waitSemaphoreCount   = gpuWait ? 1u : 0u,
                                       .pWaitSemaphores      = gpuWait ? &WAITSEM : nullptr,
                                       .pWaitDstStageMask    = gpuWait ? &WAITSTAGE : nullptr,
                                       .commandBufferCount   = 1,
                                       .pCommandBuffers      = &SLOT.command,
                                       .signalSemaphoreCount = 1u,
                                       .pSignalSemaphores    = &SLOT.outgoing};
    const VkResult       RESETSTATE = vkResetFences(m_impl->device, 1, &SLOT.fence);
    if (RESETSTATE != VK_SUCCESS) {
        checkResult(RESETSTATE, "resetting a copy slot fence");
        m_bad = true;
        return false;
    }

    const VkResult SUBMITSTATE = vkQueueSubmit(m_impl->queue, 1, &submit, SLOT.fence);
    if (!checkResult(SUBMITSTATE, "submitting the copy")) {
        if (SUBMITSTATE != VK_ERROR_DEVICE_LOST)
            m_bad = true;
        return false;
    }

    SLOT.sourceId  = SOURCE.id;
    SLOT.submitSeq = ++m_impl->submitCounter;
    SOURCE.slotsUsing++;
    SOURCE.lastUse        = ++m_impl->useCounter;
    mscDst->m_lastSlot    = SLOTIDX;
    mscDst->m_lastCopySeq = SLOT.submitSeq;
    mscDst->markSynced();

    VkSemaphoreGetFdInfoKHR info = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR, .semaphore = SLOT.outgoing, .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT};
    int                     fd   = -1;
    if (!m_impl->getSemaphoreFd || m_impl->getSemaphoreFd(m_impl->device, &info, &fd) != VK_SUCCESS) {
        log(AQ_LOG_ERROR, "drm: MSC: exporting the copy completion fence failed, the copy engine will be rebuilt");
        m_bad = true;
        return false;
    }
    outFence = Hyprutils::OS::CFileDescriptor{fd};

    ++m_impl->copies;
    if (!waitedOnProducer && waitFd >= 0) {
        if (gpuWait)
            ++m_impl->gpuWaits;
        else
            ++m_impl->hostWaits;
    }

    ACCOUNT(mode, mode == ECopyMode::Partial ? REGIONS.size() : 0);

    return true;
}

void CMSCTransfer::logStats() {
    const uint64_t  FRAMES = m_impl->damageFull + m_impl->damagePartial + m_impl->damageSkipped;
    const double    MEAN   = m_impl->damageFramePixels ? (double)m_impl->damagePixels / (double)m_impl->damageFramePixels * 100.0 : 0.0;
    const long long AGE    = (long long)std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - m_impl->started).count();

    log(AQ_LOG_DEBUG,
        std::format("drm: MSC copy stats (t+{}s): {} copies, {} gpu waits, {} host waits, {} slot waits, {} source imports cached", AGE, m_impl->copies, m_impl->gpuWaits,
                    m_impl->hostWaits, m_impl->slotWaits, m_impl->sources.size()));
    log(AQ_LOG_DEBUG,
        std::format("drm: MSC damage over {} frames (t+{}s): partial {} full {} skipped {}, mean {:.2f}% of the frame moved, {} damage rects, buckets 0:{} <1%:{} <2%:{} <5%:{} "
                    "<10%:{} <25%:{} "
                    "<50%:{} >=50%:{}",
                    FRAMES, AGE, m_impl->damagePartial, m_impl->damageFull, m_impl->damageSkipped, MEAN, m_impl->damageRects, m_impl->damageBuckets[0], m_impl->damageBuckets[1],
                    m_impl->damageBuckets[2], m_impl->damageBuckets[3], m_impl->damageBuckets[4], m_impl->damageBuckets[5], m_impl->damageBuckets[6], m_impl->damageBuckets[7]));
    const double OWED  = m_impl->damageTrackedFramePixels ? (double)m_impl->damageOwedPixels / (double)m_impl->damageTrackedFramePixels * 100.0 : 0.0;
    const double MOVED = m_impl->damageTrackedFramePixels ? (double)m_impl->damageTrackedMovedPixels / (double)m_impl->damageTrackedFramePixels * 100.0 : 0.0;
    if (m_impl->scanFrames)
        log(AQ_LOG_DEBUG,
            std::format("drm: MSC damage grid (t+{}s): {} frames, {} cells scanned, {} dirty, {:.1f}% of the scanned cells, {:.1f} us scan of {:.1f} us per frame", AGE,
                        m_impl->scanFrames, m_impl->scanCells, m_impl->scanDirtyCells, m_impl->scanCells ? 100.0 * (double)m_impl->scanDirtyCells / (double)m_impl->scanCells : 0.0,
                        m_impl->scanFrames ? (double)m_impl->scanGpuNs / (double)m_impl->scanFrames / 1000.0 : 0.0,
                        m_impl->scanFrames ? (double)m_impl->scanNs / (double)m_impl->scanFrames / 1000.0 : 0.0));
    log(AQ_LOG_DEBUG,
        std::format("drm: MSC damage full reasons: no tracking {}, size mismatch {}, unseeded {}, no reported damage {}, over the region budget {}, over {:.0f}% of the frame {}; "
                    "owed {:.2f}% vs moved {:.2f}% over {} tracked frames",
                    m_impl->damageFullNoTracking, m_impl->damageFullSizeMismatch, m_impl->damageFullUnseeded, m_impl->damageFullNoDamage, m_impl->damageFullManyRects,
                    MSC_DAMAGE_FULL_FRACTION * 100.0, m_impl->damageFullMuchArea, OWED, MOVED, m_impl->damageTrackedFrames));
}

void CMSCTransfer::log(eBackendLogLevel level, const std::string& msg) {
    if (auto backend = m_backend.lock())
        backend->log(level, msg);
}

SP<CMSCAllocator> CMSCAllocator::create(SP<CMSCTransfer> transfer, SP<CBackend> backend) {
    return SP<CMSCAllocator>(new CMSCAllocator(transfer, backend));
}

CMSCAllocator::CMSCAllocator(SP<CMSCTransfer> transfer, SP<CBackend> backend) : m_transfer(transfer), m_backend(backend) {
    ;
}

SP<IBuffer> CMSCAllocator::acquire(const SAllocatorBufferParams& params, SP<CSwapchain> swapchain) {
    if (!m_transfer)
        return nullptr;

    const auto BUFFER = m_transfer->allocateDestination(params.format == DRM_FORMAT_INVALID ? DRM_FORMAT_ARGB8888 : params.format, params.size);
    return BUFFER && BUFFER->good() ? BUFFER : nullptr;
}

SP<CBackend> CMSCAllocator::getBackend() {
    return m_backend.lock();
}

int CMSCAllocator::drmFD() {
    if (!m_transfer)
        return -1;

    const auto PRIMARY = m_transfer->primary().lock();
    return PRIMARY ? PRIMARY->drmFD() : -1;
}

eAllocatorType CMSCAllocator::type() {
    return AQ_ALLOCATOR_TYPE_GBM;
}
