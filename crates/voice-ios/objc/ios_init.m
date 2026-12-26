#import <Foundation/Foundation.h>

extern void bellbird_register_apple_backends(void);

/*
 * Static-link auto-registration hook.
 * Host Xcode targets linking libvoice_ios.a / BellbirdEngine.xcframework MUST pass
 * `-ObjC` (or `-force_load`) in OTHER_LDFLAGS so the linker retains this class and
 * executes `+load` before the first `voice_init_from_path` call.
 */
@interface BellbirdAppleBackendLoader : NSObject
@end

@implementation BellbirdAppleBackendLoader
+ (void)load {
    bellbird_register_apple_backends();
}
@end
