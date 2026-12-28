The second panel's lease (drm-lease-v1) and its touchscreen, for src/backend/drm_lease.rs. Built by build.rs on
64-bit ARM Linux when pkg-config finds wayland-client and libdrm, which the program then links.

drm_lease.c puts drm_lease.h on dslease (dslease/, MIT, LICENSE and LICENSES/ there), a small C library ported from
permissively licensed code only: Monado (the lease request), kmscube, Mesa and wlroots (mode, CRTC, plane, panel
orientation, the connector linked to the CRTC), SDL and libevdev (the evdev touchscreen). Each function names its
source. The environment variables are SECOND_SCREEN_CONNECTOR, SECOND_SCREEN_ROTATION and SECOND_SCREEN_TOUCH
(src/backend/drm_lease.rs).
