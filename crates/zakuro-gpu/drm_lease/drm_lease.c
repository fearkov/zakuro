// The lease of the second panel and its touchscreen (drm_lease.h), for src/backend/drm_lease.rs, on dslease
// (dslease/, MIT): the lease, the connector's mode and panel orientation, the connector linked to the leased CRTC before
// Vulkan's display surface is made, and the touchscreen read on a thread of its own.
#include "drm_lease.h"

#include <dslease.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static struct {
    struct dsl_lease *lease;
    struct dsl_touch_thread *touch;
    uint32_t width, height;
} lease_state;

static const char *non_empty(const char *value) { return value && value[0] ? value : NULL; }

// a touch in 0..1 of the device's axes, which run as the panel scans out, as the panel's pixel
static void on_touch(const struct dsl_touch_point *point, void *data) {
    (void)data;
    second_display_touch(point->down, (unsigned)(point->x * (lease_state.width - 1)),
                         (unsigned)(point->y * (lease_state.height - 1)));
}

bool drm_lease_acquire(const char *connector, int rotation, const char *touch_device, DrmLeaseOutput *out) {
    lease_state.lease = dsl_lease_request(non_empty(getenv("GAMESCOPE_WAYLAND_DISPLAY")), non_empty(connector));
    if (!lease_state.lease) return false;
    int fd = dsl_lease_fd(lease_state.lease);
    struct dsl_kms_target target;
    if (dsl_kms_find_target(fd, dsl_lease_connector_id(lease_state.lease), &target) != 0 ||
        dsl_kms_link_connector(fd, &target) != 0) {
        drm_lease_release();
        return false;
    }
    lease_state.width = target.width;
    lease_state.height = target.height;
    out->fd = fd;
    out->connector_id = target.connector_id;
    out->width = target.width;
    out->height = target.height;
    out->rotation = rotation >= 0 ? rotation : target.rotation;
    const char *device = non_empty(touch_device);
    if (device) lease_state.touch = dsl_touch_thread_start(strcmp(device, "auto") ? device : "bottom_touchscreen", on_touch, NULL);
    fprintf(stderr, "drm-lease: second display %ux%u, rotation %d\n", out->width, out->height, out->rotation);
    return true;
}

bool drm_lease_alive(void) { return lease_state.lease && dsl_lease_alive(lease_state.lease); }

void drm_lease_release(void) {
    dsl_touch_thread_stop(lease_state.touch);
    dsl_lease_release(lease_state.lease);
    memset(&lease_state, 0, sizeof(lease_state));
}
