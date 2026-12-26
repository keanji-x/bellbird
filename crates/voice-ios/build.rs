fn main() {
    println!("cargo:rerun-if-changed=objc/ios_init.m");

    #[cfg(target_vendor = "apple")]
    if std::env::var("CARGO_CFG_TARGET_VENDOR").as_deref() == Ok("apple") {
        cc::Build::new()
            .file("objc/ios_init.m")
            .flag("-fobjc-arc")
            .opt_level(2)
            .compile("voice_ios_init");
    }
}
