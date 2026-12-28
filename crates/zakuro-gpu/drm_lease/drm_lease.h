// The lease of the second panel and its touchscreen, for src/backend/drm_lease.rs: drm_lease.c, on dslease (dslease/, MIT).
// Zakuro makes the Vulkan surface in Rust (src/backend/vulkan_panel.rs).
#pragma once
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int fd;                 // the lease: stays open until drm_lease_release
    uint32_t connector_id;
    uint32_t width, height; // the panel's mode, as the panel scans it out
    int rotation;           // degrees: SECOND_SCREEN_ROTATION, else the connector's panel orientation
} DrmLeaseOutput;

// Asks the compositor at GAMESCOPE_WAYLAND_DISPLAY (else WAYLAND_DISPLAY) for a connector (NULL or "": the first one it
// offers). Waits up to 2 s for each of the compositor's answers, so Zakuro runs it on a thread of its own. rotation: -1 for
// the connector's panel orientation. touch_device: NULL or "" reads no touch; else an evdev device name or "auto"
// (bottom_touchscreen).
bool drm_lease_acquire(const char *connector, int rotation, const char *touch_device, DrmLeaseOutput *out);
bool drm_lease_alive(void);  // reads the compositor's events without waiting; false once the lease has ended
void drm_lease_release(void);

// The touch reader's thread: a finger at panel pixel x, y, or lifted. Defined by the caller (src/backend/drm_lease.rs).
void second_display_touch(bool down, unsigned x, unsigned y);

#ifdef __cplusplus
}
#endif
