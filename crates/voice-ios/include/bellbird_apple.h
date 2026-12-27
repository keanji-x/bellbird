#ifndef BELLBIRD_APPLE_H
#define BELLBIRD_APPLE_H

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Apple Silicon platform backend registration hook (dual-safety entry point).
 *
 * When statically linking `BellbirdEngine.xcframework`, `+[BellbirdAppleBackendLoader load]`
 * invokes this function automatically if the host target links with `-ObjC` or `-force_load`.
 * To prevent the Objective-C `+load` class from being dead-stripped in Swift/Flutter hosts
 * that omit `-ObjC`, host apps are recommended to call `bellbird_register_apple_backends()`
 * explicitly once at startup before the first `voice_init_from_path` call.
 *
 * Idempotent and safe to call multiple times. This is strictly a 0-argument backend
 * registration hook and is NOT a parallel inference C-ABI (all inference remains on the
 * frozen `voice_engine.h` + `bellbird_bridge.h` contract).
 */
void bellbird_register_apple_backends(void);

#ifdef __cplusplus
}
#endif

#endif /* BELLBIRD_APPLE_H */
