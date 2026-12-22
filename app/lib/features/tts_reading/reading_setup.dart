/// Null means the platform could not identify the selected engine.
class ReadingSetup {
  const ReadingSetup({
    this.enabled,
    this.opened = false,
    this.autoStart = false,
  });

  final bool? enabled;
  final bool opened;
  final bool autoStart;
}

enum SettingsDestination { tts, manual, general, failed }

enum ReadingPrompt { hidden, enable, resume, confirmed, unknown }

/// Opening Android settings never implies success. Only a subsequent read
/// after a user-initiated setup can produce the temporary confirmation.
class ReadingSetupState {
  ReadingSetup snapshot = const ReadingSetup();
  ReadingPrompt prompt = ReadingPrompt.hidden;
  bool _awaitingResult = false;

  void openedSettings() {
    _awaitingResult = snapshot.enabled != true;
  }

  void refresh(ReadingSetup next, {required bool modelReady}) {
    snapshot = next;
    if (next.enabled == null) {
      prompt = ReadingPrompt.unknown;
      return;
    }
    if (next.enabled!) {
      prompt = modelReady && _awaitingResult
          ? ReadingPrompt.confirmed
          : ReadingPrompt.hidden;
    } else {
      prompt = _awaitingResult || prompt == ReadingPrompt.resume
          ? ReadingPrompt.resume
          : ReadingPrompt.enable;
    }
    _awaitingResult = false;
  }

  void dismissConfirmation() {
    if (prompt == ReadingPrompt.confirmed) prompt = ReadingPrompt.hidden;
  }
}
