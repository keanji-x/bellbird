// ignore: unused_import
import 'package:intl/intl.dart' as intl;

import 'app_localizations.dart';

// ignore_for_file: type=lint

/// The translations for Spanish Castilian (`es`).
class AppLocalizationsEs extends AppLocalizations {
  AppLocalizationsEs([String locale = 'es']) : super(locale);

  @override
  String get voiceTitleNatural => 'Natural';

  @override
  String get voiceTitleBrisk => 'Ágil';

  @override
  String get voiceTitleFastCrisp => 'Rápida y nítida';

  @override
  String get voiceTitleCalmLow => 'Serena y grave';

  @override
  String get voiceTitleWarmGentle => 'Cálida y suave';

  @override
  String copyRoleName(String name) {
    return '$name copia';
  }

  @override
  String newRoleName(int index) {
    return 'Nuevo rol $index';
  }

  @override
  String get customPassageTitle => 'Texto personalizado';

  @override
  String get npuActiveTooltip => 'Motor acelerado por NPU';

  @override
  String get cpuActiveTooltip => 'Motor ejecutándose en CPU';

  @override
  String get systemSettingsTooltip => 'Ajustes de voz y sistema';

  @override
  String get modelInfoTooltip => 'Info de voz y modelo';

  @override
  String get modelInfoTitle => 'Info de voz y modelo';

  @override
  String get modelInfoActiveVoiceLabel => 'Voz activa';

  @override
  String get modelInfoActiveModelLabel => 'Modelo activo';

  @override
  String get modelInfoLocalModelFallback => 'Modelo local';

  @override
  String get modelInfoBackendLabel => 'Motor de cálculo';

  @override
  String get modelInfoSingleVoiceNote =>
      'Este modelo incluye 1 voz integrada y no admite clonación. Cambia a otro modelo para usar varios roles y clonación.';

  @override
  String get modelInfoSingleVoiceCloningUnavailableNote =>
      'Este modelo incluye 1 voz integrada. La gestión de roles no está disponible en esta sesión; cambia de modelo o inténtalo más tarde.';

  @override
  String get modelInfoMusicNote =>
      'Este modelo genera música sin conexión y no puede usarse como motor TTS del sistema.';

  @override
  String get modelInfoSwitchModelBtn => 'Cambiar modelo';

  @override
  String get chooseRoleHint => 'Elegir rol';

  @override
  String get chooseVoiceHint => 'Elegir voz';

  @override
  String get missingModelDefaultError => 'No se encontró el modelo (.qtts)';

  @override
  String missingModelNotice(String msg) {
    return '$msg · Instala un paquete de modelo o coloca .qtts en models/';
  }

  @override
  String get modelSelectTitle => 'Elegir modelo';

  @override
  String get modelSelectSubtitle =>
      'Aún no hay modelo instalado. Elige uno para empezar.';

  @override
  String get modelManageSubtitle => 'Cambia u obtén modelos locales.';

  @override
  String get modelInstalledSection => 'Instalados';

  @override
  String get modelAvailableSection => 'Disponibles';

  @override
  String get modelCapVoiceClone => 'Clonación de voz';

  @override
  String get modelCapMusicGen => 'Generación musical';

  @override
  String get modelComingSoon => 'Próximamente';

  @override
  String get modelInstalledTag => 'Instalado';

  @override
  String get modelActiveTag => 'Activo';

  @override
  String get modelPendingRestartTag => 'Aplica al reiniciar';

  @override
  String get modelGetAction => 'Obtener';

  @override
  String get modelSourceTitle => 'Origen';

  @override
  String get modelSourceCn => 'Espejo CN';

  @override
  String get modelSourceIntl => 'Global';

  @override
  String get modelSourceLocal => 'Archivo local';

  @override
  String get modelSourceCnHint => 'ModelScope China · modelscope.cn';

  @override
  String get modelSourceIntlHint => 'Hugging Face · huggingface.co';

  @override
  String get modelSourceLocalHint =>
      'Elige un archivo .bbpack o .qtts (incl. Descargas), o importa una carpeta';

  @override
  String get modelCtaCn => 'Descargar desde CN';

  @override
  String get modelCtaIntl => 'Descargar desde Global';

  @override
  String get modelCtaLocal => 'Elegir archivo (.bbpack / .qtts)';

  @override
  String get modelImportFileBtn => 'Importar archivo (.bbpack / .qtts)';

  @override
  String get modelImportFolderSecondaryBtn => 'O importar carpeta por lotes';

  @override
  String get modelImportFolderBtn => 'Importar modelo desde carpeta';

  @override
  String get modelRecheckLink => '¿Ya instalado? Comprobar';

  @override
  String get modelRecheckingLabel => 'Comprobando…';

  @override
  String get modelStageDownload => 'Descargar';

  @override
  String get modelStageExtractVerify => 'Verificar y extraer';

  @override
  String get modelStageInit => 'Cargar motor';

  @override
  String get modelStageDownloadingStatus => 'Descargando paquete (1/3)';

  @override
  String get modelStageVerifyingStatus => 'Verificando integridad… (2/3)';

  @override
  String get modelStageExtractingStatus => 'Extrayendo y verificando (2/3)';

  @override
  String get modelStageInitializingStatus => 'Cargando motor… (3/3)';

  @override
  String get modelStageCompletedStatus => 'Completado';

  @override
  String get modelStageInitFailedStatus => 'Error al cargar el motor';

  @override
  String get modelStageFailedStatus => 'Error en la descarga';

  @override
  String get modelStageCancelledStatus => 'Descarga cancelada';

  @override
  String get modelCancelDownloadBtn => 'Cancelar';

  @override
  String get modelImportStageRead => 'Leer archivo';

  @override
  String get modelImportStageVerifyExtract => 'Verificar y extraer';

  @override
  String get modelImportFailedStatus => 'Error al importar';

  @override
  String get modelImportCancelledStatus => 'Importación cancelada';

  @override
  String get modelCancelImportBtn => 'Cancelar importación';

  @override
  String get modelImportingLabel => 'Importando…';

  @override
  String get modelImportCopyingLabel => 'Leyendo paquete…';

  @override
  String get modelImportVerifyingLabel => 'Verificando paquete…';

  @override
  String get modelImportInstallingLabel => 'Instalando modelo…';

  @override
  String get modelImportInitializingLabel => 'Cargando motor…';

  @override
  String modelImportSuccessSnack(int count) {
    return 'Se importaron $count modelo(s)';
  }

  @override
  String get modelImportEmptySnack =>
      'No se encontró un modelo .bbpack o .qtts válido en esa carpeta';

  @override
  String get modelImportFailedSnack =>
      'Falló la importación. Verifica el archivo e inténtalo de nuevo.';

  @override
  String get modelUpdateRequiredNotice =>
      'Actualiza bellbird para usar este modelo';

  @override
  String get modelVersionUnknownNotice =>
      'No se pudo verificar la versión de la app. Vuelve a comprobar o actualiza bellbird.';

  @override
  String get modelVersionRecheckBtn => 'Comprobar versión';

  @override
  String get modelSourceUnpublishedNotice =>
      'Aún no publicado para este origen. Cambia de origen o importa un .bbpack local.';

  @override
  String get modelDeleteTooltip => 'Eliminar modelo';

  @override
  String get modelDeleteConfirmTitle => '¿Eliminar modelo?';

  @override
  String modelDeleteConfirmBody(String name) {
    return 'Elimina \"$name\" del almacenamiento para liberar espacio.';
  }

  @override
  String get modelDeleteActiveWarning =>
      'Este modelo está activo. La eliminación surtirá efecto al cambiar o reiniciar.';

  @override
  String get modelDeleteConfirmBtn => 'Eliminar';

  @override
  String get modelDeletedSnack => 'Modelo eliminado';

  @override
  String get modelDeleteFailedSnack => 'No se pudo eliminar el modelo';

  @override
  String get modelIncompatibleUpdateRequired => 'Requiere actualizar';

  @override
  String get modelIncompatibleArch => 'Chip incompatible';

  @override
  String get modelIncompatibleUntrustedSignature => 'Firma no confiable';

  @override
  String get modelIncompatibleGeneric => 'Incompatible';

  @override
  String get modelErrorArchIncompatible =>
      'Este modelo no coincide con la arquitectura del chip.';

  @override
  String get modelErrorUntrustedSignature =>
      'Falló la verificación de firma del paquete.';

  @override
  String get modelErrorInsufficientStorage =>
      'No hay suficiente espacio para instalar este modelo.';

  @override
  String get modelErrorFileTooLarge =>
      'El archivo excede el tamaño máximo permitido.';

  @override
  String get modelErrorSha256Mismatch =>
      'Falló la comprobación de integridad (SHA-256). Reintenta.';

  @override
  String get modelErrorConflictWithFile =>
      'Ya existe un archivo de modelo con el mismo nombre.';

  @override
  String get modelDownloadSuccessSnack => 'Modelo descargado';

  @override
  String get modelUpdateAction => 'Actualizar';

  @override
  String get modelUpdateSuccessSnack => 'Modelo actualizado';

  @override
  String get modelDownloadFailedSnack =>
      'Error de descarga. Reintenta o cambia de origen.';

  @override
  String get modelSavedNeedsRestartSnack =>
      'Archivo guardado; reinicia o revisa compatibilidad';

  @override
  String get modelSelectedRestartSnack =>
      'Modelo predeterminado elegido; reinicia para cambiar';

  @override
  String get modelSelectedActiveSnack => 'Modelo cambiado';

  @override
  String get modelSelectFailedSnack =>
      'No se pudo elegir el modelo. Verifica el archivo.';

  @override
  String get modelGuideStillMissingSnack =>
      'Aún no se detecta un modelo compatible. Revisa la instalación.';

  @override
  String get chipUnknownFallbackName => 'este chip';

  @override
  String get chipUnsupportedTitle => 'Chip aún no compatible';

  @override
  String chipUnsupportedV69NoW4a16(String chip) {
    return 'Este chip ($chip) carece de instrucciones NPU W4A16 nativas necesarias para los modelos locales. La descarga está desactivada para evitar gastar 1.6 GB.';
  }

  @override
  String chipUnsupportedMediatekNpuClosed(String chip) {
    return 'La NPU de este chip ($chip) aún no está abierta a apps de terceros, por lo que no se puede activar la aceleración NPU. Planeamos añadir soporte mediante Vulkan GPU más adelante.';
  }

  @override
  String chipUnsupportedGeneric(String chip) {
    return 'bellbird actualmente solo admite NPUs Qualcomm Snapdragon con aceleración W4A16 nativa, no $chip. La descarga está desactivada para evitar gastar 1.6 GB.';
  }

  @override
  String get chipDetectedLabel => 'Chip detectado';

  @override
  String get chipSupportedRangeLabel => 'Chips compatibles';

  @override
  String get chipSupportedRangeValue =>
      'Snapdragon 8 Elite Gen 6 (v85) · 8 Elite Gen 5 (v81) · 8 Elite (v79) · 8 Gen 3 (v75) · 8 Gen 2 (v73)';

  @override
  String get chipViewSupportedDevicesBtn =>
      'Ver dispositivos compatibles y progreso';

  @override
  String get chipRequestDeviceBtn => 'Solicitar soporte para dispositivo';

  @override
  String get chipDetectOnlyTitle => 'Chip pendiente de verificación';

  @override
  String get chipUnknownTitle => 'Chip no reconocido';

  @override
  String chipDetectOnlyBody(String chip) {
    return 'Se detectó $chip, pendiente de verificación en dispositivo real. Copia el resumen abajo o usa Bellbird-Detect.apk (sin permisos) para generar el informe completo para GitHub.';
  }

  @override
  String get chipUnknownBody =>
      'No se pudo emparejar este chip con la lista compatible. Copia el resumen abajo o usa Bellbird-Detect.apk (sin permisos) para generar el informe completo para GitHub.';

  @override
  String get chipSanitizedInfoLabel =>
      'Info de hardware sanitizada (sin IMEI / ID / serie)';

  @override
  String get chipCopyHardwareBtn => 'Copiar info sanitizada';

  @override
  String get chipHardwareCopiedSnack => 'Info de hardware sanitizada copiada';

  @override
  String get chipSubmitReportBtn => 'Enviar reporte en GitHub';

  @override
  String get chipDownloadDetectBtn => 'Descargar Bellbird-Detect.apk';

  @override
  String get chipLinkCopiedSnack =>
      'No se pudo abrir el navegador; enlace copiado';

  @override
  String get chipManageUnsupportedV69NoW4a16 =>
      'Este chip carece de NPU W4A16 nativa. Las descargas en línea están desactivadas.';

  @override
  String get chipManageUnsupportedMediatekNpuClosed =>
      'La NPU de MediaTek aún no está abierta. Las descargas en línea están desactivadas.';

  @override
  String get chipManageUnsupportedGeneric =>
      'Este chip aún no admite aceleración NPU. Las descargas en línea están desactivadas.';

  @override
  String get chipManageNeedsAdaptationNotice =>
      'Este chip está pendiente de verificación. Las descargas en línea están desactivadas.';

  @override
  String get chipManageViewDevicesLink => 'Dispositivos compatibles ›';

  @override
  String get chipManageCopyHardwareLink => 'Copiar info ›';

  @override
  String get settingsModelsTitle => 'Modelos';

  @override
  String get settingsModelsSubtitle =>
      'Cambia, descarga o importa modelos locales';

  @override
  String get settingsModelsUpdateAvailable => 'Actualizar';

  @override
  String get settingsBenchmarkTitle => 'Rendimiento';

  @override
  String get settingsBenchmarkSubtitle => 'Mide la velocidad del modelo activo';

  @override
  String get benchmarkTitle => 'Rendimiento';

  @override
  String get benchmarkIdleHeading => 'Mide este modelo en tu móvil';

  @override
  String get benchmarkRtfDefinition =>
      'RTF (factor en tiempo real): segundos para generar 1 segundo de voz. Cuanto menor, más rápido. Usa la autocomprobación de 5 s solo para este modelo.';

  @override
  String get benchmarkIdleMeta => 'Tarda unos 5 segundos · Solo en local';

  @override
  String get benchmarkStartBtn => 'Iniciar prueba';

  @override
  String get benchmarkRunning => 'Probando…';

  @override
  String get benchmarkRerunBtn => 'Probar de nuevo';

  @override
  String get benchmarkCopyBtn => 'Copiar resultado';

  @override
  String get benchmarkCopiedSnack => 'Resumen copiado';

  @override
  String get benchmarkTierSmooth => 'Fluido';

  @override
  String get benchmarkTierMarginal => 'Justo';

  @override
  String get benchmarkTierSlow => 'Lento';

  @override
  String get benchmarkTierSmoothDesc => 'Más rápido que la lectura';

  @override
  String get benchmarkTierMarginalDesc => 'Cerca del tiempo real';

  @override
  String get benchmarkTierSlowDesc => 'Puede entrecortarse';

  @override
  String benchmarkResultExplain(String rtfText) {
    return 'Genera 1 segundo de voz en $rtfText segundos. Menor es más rápido.';
  }

  @override
  String get benchmarkTtfaLabel => 'Primer audio (TTFA)';

  @override
  String get benchmarkBackendLabel => 'Motor de aceleración';

  @override
  String get benchmarkBackendNpu => 'NPU activa';

  @override
  String get benchmarkBackendCpu => 'Solo CPU';

  @override
  String get benchmarkBackendUnknown => 'Desconocido';

  @override
  String get benchmarkNoModelLabel => 'Modelo actual';

  @override
  String get benchmarkNotTested => 'Sin probar';

  @override
  String get benchmarkTriggerAction => 'Probar';

  @override
  String get benchmarkSwitchToModelBtn => 'Cambiar a este modelo para probar';

  @override
  String get benchmarkSwitchPickerTitle => 'Elegir modelo a probar';

  @override
  String get benchmarkInactiveHint =>
      'Actualmente se ejecuta otro modelo. Cambia primero a este modelo para probarlo.';

  @override
  String get benchmarkBusyError => 'Ya hay una prueba en curso.';

  @override
  String get benchmarkNotReadyError =>
      'No hay ningún modelo listo para probar.';

  @override
  String get benchmarkCancelledError => 'Prueba cancelada.';

  @override
  String get benchmarkFailedError => 'La prueba falló. Inténtalo de nuevo.';

  @override
  String get preparingVoice => 'Preparando voz';

  @override
  String get engineLoadingBadge => 'Cargando';

  @override
  String get engineCalibrationBadge => 'Calibrando';

  @override
  String get bootSwitchModelAction => 'Cambiar modelo';

  @override
  String get engineStepVerify => 'Verificar';

  @override
  String get engineStepLoad => 'Cargar';

  @override
  String get engineStepReady => 'Listo';

  @override
  String get engineStatusDiscovering => 'Buscando modelos locales…';

  @override
  String get engineStatusVerifying => 'Verificando modelo…';

  @override
  String engineStatusVerifyingModel(String modelName) {
    return 'Verificando modelo… ($modelName)';
  }

  @override
  String get engineStatusLoadingEngine => 'Cargando motor del modelo…';

  @override
  String engineStatusLoadingEngineModel(String modelName) {
    return 'Cargando motor del modelo… ($modelName)';
  }

  @override
  String get engineStatusCompilingNpu =>
      'Compilando gráficos de aceleración para tu chip (solo la primera vez, puede tardar ~30–60 s)…';

  @override
  String engineStatusCompilingNpuModel(String modelName) {
    return 'Compilando gráficos de aceleración para tu chip (solo la primera vez, puede tardar ~30–60 s)… ($modelName)';
  }

  @override
  String get engineStatusReady => 'Motor listo';

  @override
  String get queuedPlaybackHint =>
      'Se reproducirá en cuanto el motor esté listo…';

  @override
  String get playbackFailed => 'Error de reproducción';

  @override
  String get diagnostics => 'Diagnóstico';

  @override
  String get diagnosticsHint => 'Revisa antes de compartir';

  @override
  String get localOnly => 'Generado en este dispositivo';

  @override
  String get diagnosticsPrivacy =>
      'Solo estadísticas. Sin texto, audio, nombres de voz ni IDs del dispositivo. Sin envíos automáticos.';

  @override
  String get diagnosticsClipboard =>
      'Copiar usa el portapapeles. GitHub abre un reporte vacío; tú eliges qué pegar.';

  @override
  String get runSelfCheck => 'Ejecutar autoprueba de 5 s';

  @override
  String get selfCheckRunning => 'Ejecutando…';

  @override
  String get selfCheckSummaryHealthy => 'Autoprueba superada';

  @override
  String get selfCheckSummarySubgraphAnomaly =>
      'Anomalía de cálculo del modelo';

  @override
  String get selfCheckSummaryAnchorIssue => 'Problema con el ancla de voz';

  @override
  String get selfCheckSummaryStreamBoundaryArtifact =>
      'Salto de audio entre bloques';

  @override
  String get selfCheckSummaryPcmAnomaly => 'Anomalía en la salida de audio';

  @override
  String get selfCheckSummarySlowOrFallback =>
      'Síntesis lenta o ruta de respaldo';

  @override
  String get selfCheckSummaryEngineNotReady => 'Motor no disponible';

  @override
  String get selfCheckHint =>
      'Texto público fijo y voz integrada. Solo se puede guardar el clip de prueba.';

  @override
  String get selfCheckFailed => 'Prueba incompleta. Inténtalo más tarde.';

  @override
  String get exportSelfCheck => 'Guardar WAV de prueba';

  @override
  String get selfCheckSaved => 'WAV de prueba guardado';

  @override
  String get selfCheckSaveFailed => 'No se pudo guardar el WAV de prueba';

  @override
  String get exportReport => 'Guardar informe .txt';

  @override
  String get reportSaved => 'Informe guardado';

  @override
  String get reportSaveFailed => 'No se pudo guardar el informe';

  @override
  String get copyReport => 'Copiar informe';

  @override
  String get openIssue => 'Abrir incidencias en GitHub';

  @override
  String get reportCopied => 'Informe copiado';

  @override
  String get reportFailed => 'Informe no disponible';

  @override
  String get copyFailed => 'No se pudo copiar el informe';

  @override
  String get issueFailed => 'No se pudo abrir GitHub';

  @override
  String get voicesUnavailable => 'No se pudieron cargar las voces.';

  @override
  String get retry => 'Reintentar';

  @override
  String get systemTtsEnabledShort => 'Activado';

  @override
  String get systemTtsEnabledSemantics =>
      'bellbird es el motor TTS del sistema';

  @override
  String get setupPromptEnable => 'Usar como TTS del sistema';

  @override
  String get setupPromptResume => 'Completar ajuste de TTS';

  @override
  String get setupPromptUnknown => 'Sin verificar · Comprobar';

  @override
  String get editAuditionTextTooltip => 'Editar texto de prueba';

  @override
  String get cancelPreviewLabel => 'Cancelar prueba';

  @override
  String get pausePreviewLabel => 'Pausar prueba';

  @override
  String get startPreviewLabel => 'Reproducir prueba';

  @override
  String get prevRoleLabel => 'Rol anterior';

  @override
  String get prevVoiceLabel => 'Voz anterior';

  @override
  String get nextRoleLabel => 'Siguiente rol';

  @override
  String get nextVoiceLabel => 'Siguiente voz';

  @override
  String get switchRoleTooltip => 'Cambiar rol';

  @override
  String get switchVoiceTooltip => 'Cambiar voz';

  @override
  String get switchVoiceFailedSnack => 'No se pudo cambiar la voz. Reintenta.';

  @override
  String get updateRoleFailedSnack =>
      'No se pudo actualizar el rol. Reintenta.';

  @override
  String get voiceSettingsTitle => 'Ajustes de voz';

  @override
  String get settingsEngineSectionTitle => 'Motor y cómputo';

  @override
  String get settingsSystemReadingSectionTitle => 'Lectura del sistema';

  @override
  String get settingsGeneralSectionTitle => 'General y soporte';

  @override
  String get openAppInfoFallbackSnack =>
      'No se pudo abrir. Busca bellbird en Información de la app.';

  @override
  String get systemTtsEngineTitle => 'Motor TTS del sistema';

  @override
  String get systemTtsSelectAction => 'Elegir';

  @override
  String get systemTtsRecheckAction => 'Comprobar';

  @override
  String get systemTtsSubtitleEnabled => 'Usando bellbird actualmente';

  @override
  String get systemTtsSubtitleDisabled =>
      'Elige bellbird para escuchar en apps de lectura';

  @override
  String get systemTtsSubtitleUnknown =>
      'No se puede verificar el motor TTS activo';

  @override
  String get viewSetupSteps => 'Ver pasos de configuración';

  @override
  String get lockScreenSectionTitle => '¿Se detiene al bloquear la pantalla?';

  @override
  String get batterySettingsTitle => 'Ajustes de batería';

  @override
  String get batterySettingsSubtitle =>
      'Quita restricciones de batería en segundo plano';

  @override
  String get autoStartTitle => 'Inicio en segundo plano';

  @override
  String get autoStartSubtitle =>
      'Permite que las apps de lectura activen bellbird';

  @override
  String get languageSectionTitle => 'Idioma';

  @override
  String get languageSystemLabel => 'Sistema';

  @override
  String get guideTitleFailed => 'No se pudieron abrir los ajustes';

  @override
  String get guideTitleManual => 'Buscar ajustes de TTS';

  @override
  String get guideTitleDefault => 'Usar bellbird como TTS';

  @override
  String get guideSubtitleFailed =>
      'Sigue estos pasos manualmente o inténtalo de nuevo.';

  @override
  String get guideSubtitleManual =>
      'No se pudo abrir TTS directamente. Búscalo en Ajustes.';

  @override
  String get guideSubtitleDefault =>
      'Las apps con TTS del sistema usarán la voz seleccionada.';

  @override
  String get guideStepSearchTitle => 'Busca «Texto a voz»';

  @override
  String get guideStepSearchDesc => 'Abre los Ajustes del teléfono y búscalo';

  @override
  String get guideStepPreferredTitle => 'Toca «Motor preferido»';

  @override
  String get guideStepPreferredDesc =>
      'En los ajustes de Texto a voz del teléfono';

  @override
  String get guideStepSelectTitle => 'Selecciona bellbird';

  @override
  String get guideStepSelectDesc => 'Confirma el aviso y vuelve aquí';

  @override
  String get guideStepReaderTitle => 'Vuelve a tu app de lectura';

  @override
  String get guideStepReaderDesc =>
      'Elige el TTS del sistema en lectura en voz alta';

  @override
  String get guideActionManual => 'Abrir ajustes del sistema';

  @override
  String get guideActionDefault => 'Abrir ajustes de TTS';

  @override
  String get excerptSheetTitle => 'Texto de prueba';

  @override
  String get excerptInputHint => 'Escribe o pega un texto';

  @override
  String get excerptPreviewAction => 'Escuchar';

  @override
  String get curatedPassagesTitle => 'Fragmentos seleccionados';

  @override
  String get selectVoiceTitle => 'Elegir voz';

  @override
  String get selectRoleTitle => 'Elegir rol';

  @override
  String get createRoleAction => 'Nuevo';

  @override
  String get myRolesSection => 'Mis roles';

  @override
  String get builtinStylesSection => 'Estilos integrados';

  @override
  String manageRoleTooltip(String title) {
    return 'Gestionar $title';
  }

  @override
  String get voiceRowPauseHint => 'Pausar';

  @override
  String get voiceRowPlayHint => 'Reproducir';

  @override
  String get voiceRowSwitchAndPlayHint => 'Elegir y reproducir';

  @override
  String get roleLockedTimbre => 'Timbre personalizado fijado';

  @override
  String get roleLinkedReference => 'Voz de referencia vinculada';

  @override
  String get roleOriginalVoice => 'Voz original';

  @override
  String get roleActionEdit => 'Editar rol';

  @override
  String get roleActionDuplicate => 'Duplicar rol';

  @override
  String get roleActionDelete => 'Eliminar rol';

  @override
  String deleteRoleConfirmTitle(String title) {
    return '¿Eliminar «$title»?';
  }

  @override
  String get deleteAction => 'Eliminar';

  @override
  String get cancelAction => 'Cancelar';

  @override
  String get backTooltip => 'Atrás';

  @override
  String get editRoleTitle => 'Editar rol';

  @override
  String get newRoleTitle => 'Nuevo rol';

  @override
  String get savingSemantics => 'Guardando';

  @override
  String get saveAction => 'Guardar';

  @override
  String get roleNameHint => 'Nombre';

  @override
  String get rolePromptDesignHint => 'Describe voz, tono o ritmo';

  @override
  String get rolePromptCloneHint => 'Añade tono o ritmo (opcional)';

  @override
  String get roleGuideDesignFormula => 'Voz · tono · ritmo';

  @override
  String get roleGuideCloneFormula => 'Voz fijada · toca para ajustar el tono';

  @override
  String get roleValidationInvalidPrompt =>
      'Describe el estilo de habla con palabras';

  @override
  String roleValidationNameTooLong(int max) {
    return 'El nombre admite hasta $max caracteres';
  }

  @override
  String roleValidationPromptTooLong(int max) {
    return 'El estilo admite hasta $max caracteres';
  }

  @override
  String get roleValidationDuplicateName => 'Este nombre ya está en uso';

  @override
  String roleValidationMaxRoles(int max) {
    return 'Límite de $max roles alcanzado. Elimina uno primero.';
  }

  @override
  String get discardChangesTitle => '¿Descartar cambios?';

  @override
  String get discardChangesDetail => 'Se perderán los cambios sin guardar.';

  @override
  String get discardAction => 'Descartar';

  @override
  String get saveRoleFailedError =>
      'No se pudo guardar. Tus cambios siguen aquí; reintenta.';

  @override
  String get editLineTitle => 'Cambiar frase';

  @override
  String get editLineHint => 'Escribe una frase de prueba';

  @override
  String get doneAction => 'Listo';

  @override
  String get referenceAudioTitle => 'Audio de referencia';

  @override
  String get retrimAction => 'Recortar de nuevo';

  @override
  String get replaceFileAction => 'Elegir otro archivo';

  @override
  String get importAnchorAction => 'Importar WAV';

  @override
  String get importAnchorFailedError =>
      'Archivo WAV no válido (WAV mono 16 bits ≤10 s).';

  @override
  String get roleActionExportAnchor => 'Exportar WAV';

  @override
  String get exportAnchorSuccessSnack => 'Ancla WAV exportada.';

  @override
  String get exportAnchorFailedSnack => 'No se pudo exportar el WAV.';

  @override
  String get recordVoiceAction => 'Grabar voz';

  @override
  String get rerecordVoiceAction => 'Grabar de nuevo';

  @override
  String get recordingInProgressLabel => 'Grabando';

  @override
  String get recordingHintLine =>
      'Lee 3–10 s: «La brisa de la tarde es suave y serena.»';

  @override
  String get recordingConsentNote => 'Sin conexión · Solo tu voz o con permiso';

  @override
  String get recordingMinDurationHint => 'Sigue hablando…';

  @override
  String get recordingFinishAndCloneAction => 'Listo y clonar';

  @override
  String get recordingCloningLabel => 'Clonando tu voz…';

  @override
  String get recordingDefaultClipName => 'Grabación local';

  @override
  String get recordingPermissionDeniedError =>
      'Se necesita permiso de micrófono para grabar tu voz.';

  @override
  String get openSettingsAction => 'Abrir ajustes';

  @override
  String get recordingNoSpeechError =>
      'La grabación es muy corta o baja. Acércate e inténtalo de nuevo.';

  @override
  String get recordingFailedError =>
      'No se pudo grabar. Comprueba el micrófono e inténtalo de nuevo.';

  @override
  String get importLoadingLabel => 'Cargando…';

  @override
  String get importAudioVideoLabel => 'Importar video o audio';

  @override
  String get replaceReferenceLabel => 'Cambiar audio de referencia';

  @override
  String get savedVoiceLabel => 'Voz guardada';

  @override
  String clipDurationLabel(String seconds) {
    return '  $seconds s';
  }

  @override
  String get removeReferenceTooltip => 'Quitar audio de referencia';

  @override
  String get removeReferenceTitle => '¿Quitar audio de referencia?';

  @override
  String get removeReferenceDetail =>
      'Conserva el nombre y estilo con la voz integrada.';

  @override
  String get removeAction => 'Quitar';

  @override
  String get importNoSpeechError => 'Elige un clip de voz más largo y claro';

  @override
  String get importReadFailedError =>
      'No se pudo leer el audio. Elige un audio o video con voz.';

  @override
  String get rolePreviewFailedHint =>
      'Error al reproducir: toca la onda para reintentar';

  @override
  String get cancelGenerationLabel => 'Cancelar generación';

  @override
  String get pausePlaybackLabel => 'Pausar reproducción';

  @override
  String get playThisLineLabel => 'Reproducir esta frase';

  @override
  String get cloningVoiceTitle => 'Clonando voz';

  @override
  String get trimVoiceTitle => 'Recortar voz';

  @override
  String get cancelProcessingAction => 'Cancelar';

  @override
  String get trimHeading => 'Elige un fragmento claro de voz';

  @override
  String get trimSubheading =>
      'Elige una sola voz clara. Se usan hasta 4,8 s del clip como referencia.';

  @override
  String get trimStartLabel => 'Inicio';

  @override
  String get trimEndLabel => 'Fin';

  @override
  String get trimEarlierTooltip => '0,1 s antes';

  @override
  String get trimLaterTooltip => '0,1 s después';

  @override
  String get trimPrevSegmentTooltip => 'Tramo anterior';

  @override
  String get trimNextSegmentTooltip => 'Tramo siguiente';

  @override
  String trimSelectedDuration(String seconds) {
    return 'Seleccionado: $seconds s';
  }

  @override
  String get stopOriginalTooltip => 'Detener original';

  @override
  String get playOriginalTooltip => 'Reproducir original';

  @override
  String get voiceConsentLabel => 'Es mi voz o tengo permiso para usarla';

  @override
  String get useThisClipAction => 'Usar este fragmento';

  @override
  String get trimPlayError =>
      'Error de reproducción. Selecciona otro fragmento.';

  @override
  String get trimSeekError =>
      'No se pudo cargar este tramo. Prueba otra posición.';

  @override
  String get trimEnrollError =>
      'No se pudo extraer la voz. Prueba un clip más claro.';

  @override
  String engineStatusCheckFailed(String error) {
    return 'Error al comprobar el motor: $error';
  }

  @override
  String get radioPresetLofiPiano => 'Piano nocturno · Lo-Fi';

  @override
  String get radioPresetRainyJazz => 'Jazz de lluvia · Jazz';

  @override
  String get radioPresetMorningFolk => 'Guitarra matinal · Folk';

  @override
  String get radioPresetFocusAmbient => 'Enfoque sereno · Ambient';

  @override
  String get radioPresetCityPop => 'Sinte al ocaso · City Pop';

  @override
  String get radioPresetTeaChamber => 'Cuerdas de té · Chamber';

  @override
  String get radioPresetIndieVocal => 'Murmullo indie · Vocal';

  @override
  String get radioPresetDefault => 'Infinity FM';

  @override
  String get radioChooseChannelHint => 'Elegir emisora o favoritos';

  @override
  String get radioStageArrange => 'Componer';

  @override
  String get radioStageRender => 'Renderizar';

  @override
  String get radioStageDecode => 'Decodificar';

  @override
  String get radioStatusIdle =>
      'Pulsa reproducir para iniciar la radio infinita';

  @override
  String get radioStatusPaused => 'En pausa · pulsa para continuar';

  @override
  String get radioStatusPlayingPreparing => 'Radio en reproducción';

  @override
  String get radioStatusPlayingFavorite => 'Reproduciendo clip WAV guardado';

  @override
  String get radioStatusLockedPlaying => 'Reproduciendo canción fijada';

  @override
  String get radioStatusLockedCompleted => 'Esta toma terminó';

  @override
  String get radioStatusSavedClip => 'Guardado en WAV local';

  @override
  String get radioStatusSaveFailed => 'Aún no hay audio para guardar';

  @override
  String get radioStatusError => 'Generación pausada · pulsa para reintentar';

  @override
  String get radioTuneTooltip => 'Afinar frecuencia';

  @override
  String get radioSkipTooltip => 'Siguiente tramo';

  @override
  String get radioPlayTooltip => 'Reproducir radio';

  @override
  String get radioPauseTooltip => 'Pausar radio';

  @override
  String get radioStopGeneratingTooltip => 'Cancelar generación';

  @override
  String get radioFavoriteTooltip => 'Guardar últimos 30 s en WAV';

  @override
  String get radioLibraryTooltip => 'Emisoras y favoritos';

  @override
  String get radioTunePromptLabel => 'Descripción sonora';

  @override
  String get radioTunePromptHint =>
      'Déjalo vacío para usar el estilo del canal';

  @override
  String get radioTuneBpmLabel => 'Tempo (BPM)';

  @override
  String get radioComposerTitle => 'Estudio';

  @override
  String get radioComposerGenerate => 'Aplicar y reproducir';

  @override
  String get radioComposerPlaybackSection => 'Calidad';

  @override
  String get radioStationCreateShort => 'Nuevo';

  @override
  String get radioBpmShortLabel => 'Tempo';

  @override
  String get radioBpmResetShort => 'Restablecer';

  @override
  String get radioFmFrequencyLabel => 'Frecuencia';

  @override
  String get radioBpmAutoTag => 'Auto';

  @override
  String get radioBpmResetDefault => 'Restablecer';

  @override
  String get radioQualityI => 'I Rápido';

  @override
  String get radioQualityII => 'II Equilibrado';

  @override
  String get radioQualityIII => 'III Estudio';

  @override
  String get radioWriteLyricsEntry => 'Escribir letra';

  @override
  String get radioStationCreateTitle => 'Nueva emisora';

  @override
  String get radioStationEditTitle => 'Editar emisora';

  @override
  String get radioStationCommitAction => 'Guardar';

  @override
  String get radioStationSaveAction => 'Guardar';

  @override
  String get radioStationPickFreeFreq => 'Frecuencia libre';

  @override
  String get radioStationPickFreeFreqHint =>
      'Desliza para elegir una frecuencia libre';

  @override
  String get radioStationNameLabel => 'Nombre';

  @override
  String get radioStationPaletteLabel => 'Paleta';

  @override
  String get radioStationDescAndBpmLabel => 'Descripción y tempo';

  @override
  String get radioStationRestoreDefault => 'Restaurar';

  @override
  String get radioStationDelete => 'Eliminar emisora';

  @override
  String get radioStationCreateFooterHint =>
      'Las emisoras propias aparecen como ◉ en el dial FM.';

  @override
  String get radioPaletteDustyRose => 'Rosa viejo';

  @override
  String get radioPaletteSlateMist => 'Bruma azul';

  @override
  String get radioPaletteSageAsh => 'Salvia';

  @override
  String get radioPaletteOatKhaki => 'Arena';

  @override
  String get radioPaletteLilacSmoke => 'Lila humo';

  @override
  String get radioPaletteTerracotta => 'Terracota';

  @override
  String get radioPaletteCeladonPorcelain => 'Porcelana celadón';

  @override
  String get radioPaletteIndigoInk => 'Tinta índigo';

  @override
  String get radioStationeryTitleHint => 'Título de la letra';

  @override
  String get radioStationeryPlaceholder =>
      'Escribe estrofas libres · Toca la línea lateral';

  @override
  String get radioSectionIntro => 'Intro';

  @override
  String get radioSectionVerse => 'Estrofa';

  @override
  String get radioSectionPreChorus => 'Pre-estribillo';

  @override
  String get radioSectionChorus => 'Estribillo';

  @override
  String get radioSectionBridge => 'Puente';

  @override
  String get radioSectionOutro => 'Final';

  @override
  String get radioSectionInterlude => 'Interludio';

  @override
  String get radioRemoveBlock => 'Quitar';

  @override
  String get radioLibraryArchiveTitle => 'Archivo';

  @override
  String get radioTabSongs => 'Canciones';

  @override
  String get radioTabLyrics => 'Letras';

  @override
  String get radioSongsEmptyTitle => 'Sin canciones guardadas';

  @override
  String get radioSongsEmptyHint =>
      'Pulsa el corazón al escuchar para guardar en WAV.';

  @override
  String get radioLyricsEmptyTitle => 'Sin borradores de letra';

  @override
  String get radioLyricsEmptyHint =>
      'Escribe una letra desde Estudio o pulsa +.';

  @override
  String radioLyricSongCount(int count) {
    return '$count pistas';
  }

  @override
  String get radioLyricNoSongsYet => 'Sin pista';

  @override
  String get radioLyricBuiltinHint => 'Ejemplo · Toca para cantar';

  @override
  String radioLyricOriginTag(String title) {
    return '«$title»';
  }

  @override
  String get radioBackToInstrumental =>
      'Volver a instrumental (conservar letras)';

  @override
  String get radioShowAllSongs => 'Ver todo';

  @override
  String get radioPlayingTag => 'Sonando';

  @override
  String get radioStudioSaveFailed =>
      'No se pudo guardar; se restauró el estado anterior';

  @override
  String get radioThermalSevereHint =>
      'Dispositivo tibio · preparando con calma';

  @override
  String get radioThermalCriticalHint =>
      'Dispositivo caliente · búfer pausado para enfriar';

  @override
  String get radioDeleteFavoriteTooltip => 'Eliminar clip guardado';

  @override
  String get radioFavoritePlayFailed => 'No se pudo reproducir el clip';

  @override
  String get benchmarkMusicIdleHeading => 'Mide la música en tu móvil';

  @override
  String get benchmarkMusicRtfDefinition =>
      'RTF musical: segundos para generar 1 s de audio estéreo a 48 kHz. Con doble búfer al 30%, ≤ 0.70 permite radio infinita sin cortes.';

  @override
  String get benchmarkMusicIdleMeta =>
      'Usa una muestra instrumental de 10 s · Sin conexión';

  @override
  String get benchmarkMusicTierSmoothDesc => 'Radio infinita sin cortes';

  @override
  String get benchmarkMusicTierMarginalDesc => 'Generación en tiempo real';

  @override
  String get benchmarkMusicTierSlowDesc => 'Generación sin conexión';

  @override
  String get deleteRoleConfirmDetailActive =>
      'Volverá a «Natural». Esta acción no se puede deshacer.';

  @override
  String get deleteRoleConfirmDetail => 'Esta acción no se puede deshacer.';

  @override
  String get roleDesignExample1 => 'Mujer joven, alegre y clara';

  @override
  String get roleDesignExample2 => 'Hombre maduro, grave y sereno';

  @override
  String get roleDesignExample3 => 'Mujer nítida, ágil y clara';

  @override
  String get roleDesignExample4 => 'Hombre joven, suave y pausado';

  @override
  String get roleDesignExample5 => 'Mujer grave, lenta y misteriosa';

  @override
  String get roleDesignExample6 => 'Narrador mayor, algo ronco';

  @override
  String get roleDesignExample7 => 'Hombre alegre, tono juguetón';

  @override
  String get roleDesignExample8 => 'Locutora cálida de radio nocturna';

  @override
  String get roleDesignExample9 => 'Mujer serena, dicción precisa';

  @override
  String get roleCloneExample1 => 'Ritmo rápido, firme y nítido';

  @override
  String get roleCloneExample2 => 'Algo ágil, tono luminoso';

  @override
  String get roleCloneExample3 => 'Cálida, suave y pausada';

  @override
  String benchmarkMusicResultExplainSmooth(String rtfText) {
    return 'Genera 1 s de música estéreo en $rtfText s. Listo para radio infinita sin cortes con doble búfer al 30%.';
  }

  @override
  String benchmarkMusicResultExplainMarginal(String rtfText) {
    return 'Genera 1 s de música estéreo en $rtfText s. Generación en tiempo real; pueden haber breves pausas.';
  }

  @override
  String benchmarkMusicResultExplainSlow(String rtfText) {
    return 'Genera 1 s de música estéreo en $rtfText s. Orientado a generación sin conexión con pausas de búfer.';
  }

  @override
  String get crashLoopRecoveryTitle =>
      'La inicialización anterior se interrumpió. La carga automática está en pausa.';

  @override
  String get crashLoopCopyReport => 'Abrir diagnóstico';

  @override
  String get crashLoopRetryInit => 'Reintentar carga';

  @override
  String get radioPrevTooltip => 'Anterior';

  @override
  String get radioResumeLastHint => 'Última escucha · Toca para reanudar';

  @override
  String radioResumeCacheSubhint(int count) {
    return '$count recientes en caché · Arrastra para saltar';
  }

  @override
  String radioRecentCacheEntry(int count) {
    return 'Caché reciente ($count · guardar)';
  }

  @override
  String get radioPromoteFavoriteTooltip => 'Guardar en favoritos';

  @override
  String radioUpNextPreparingPct(int pct) {
    return 'Preparando siguiente · $pct%';
  }

  @override
  String radioUpNextPreparingStage(String stage) {
    return 'Preparando siguiente · $stage';
  }

  @override
  String get radioUpNextReadyTap => 'Siguiente lista · Toca para pasar ›';

  @override
  String get radioSharePosterTooltip => 'Compartir póster de radio';

  @override
  String get radioImportPosterTooltip => 'Importar póster';

  @override
  String get radioShareTrackTitle => 'Enviar una radio portátil';

  @override
  String get radioShareStationTitle => 'Compartir radio propia';

  @override
  String get radioShareActionPoster => 'Compartir póster';

  @override
  String get radioShareActionSaveGallery => 'Guardar en galería';

  @override
  String get radioShareActionWav => 'Compartir .wav';

  @override
  String get radioShareDecoderHint =>
      'Quien reciba la imagen puede abrirla en bellbird para recrear la receta offline en NPU.';

  @override
  String get radioShareOverCapacityTitle =>
      'La letra supera la capacidad de la rejilla';

  @override
  String radioShareOverCapacityDetail(int requiredBytes, int maxBytes) {
    return 'Carga comprimida: $requiredBytes B (límite $maxBytes B en T2 88×40). No se reducen los puntos ni se recorta en silencio.';
  }

  @override
  String get radioShareFieldTooLongTitle =>
      'El campo supera el límite de caracteres';

  @override
  String radioShareFieldTooLongDetail(
    String fieldName,
    int actualChars,
    int maxChars,
  ) {
    return '$fieldName tiene $actualChars caracteres (límite $maxChars). Acórtalo e inténtalo de nuevo; nada se recorta en silencio.';
  }

  @override
  String get radioShareFieldTitle => 'Título';

  @override
  String get radioShareFieldStationName => 'Nombre de la estación';

  @override
  String get radioShareFieldCaption => 'Descripción';

  @override
  String get radioShareFieldLyrics => 'Letra';

  @override
  String get radioShareWithoutLyricsAction =>
      'Compartir solo la receta sin letra';

  @override
  String get radioShareRestoreLyricsAction => 'Incluir letra';

  @override
  String get radioShareSavedGallerySnack =>
      'Póster guardado en Pictures/Bellbird';

  @override
  String get radioShareSavedFallbackSnack =>
      'Se abrió compartir para guardar el póster';

  @override
  String get radioShareFailedSnack => 'No se pudo exportar el póster';

  @override
  String get radioShareWavFailedSnack => 'No se pudo compartir el archivo .wav';

  @override
  String get radioImportFailedSnack =>
      'No se encontró una rejilla válida de bellbird';

  @override
  String get radioImportQueueBusySnack =>
      'La cola de importación está ocupada; inténtalo en un momento';

  @override
  String get radioImportConfirmTitle => 'Receta perforada leída';

  @override
  String radioImportFreqAvailable(String freq) {
    return 'FM $freq · Frecuencia libre';
  }

  @override
  String radioImportFreqRelocated(String origFreq, String nextFreq) {
    return 'FM $origFreq ocupada · Reubicada en FM $nextFreq';
  }

  @override
  String get radioImportPlayNowAction => 'Importar y regenerar en NPU';

  @override
  String get radioImportSaveOnlyAction => 'Guardar solo estación y letra';

  @override
  String get radioImportSavedSnack =>
      'Guardado en tu dial FM y cuaderno de letras';

  @override
  String get radioImportStationSavedLyricsFailedSnack =>
      'Estación importada, pero no se pudo guardar la letra (cuaderno lleno o error de escritura)';

  @override
  String get radioImportLyricsLabel => 'Letra';

  @override
  String get radioImportNoLyricsHint => 'Receta instrumental';

  @override
  String radioImportTierBadge(int tier, int cols, int rows) {
    return 'T$tier · $cols×$rows · RS-ECC';
  }

  @override
  String get radioPosterScanCaption => 'OFFLINE NPU · ESCANEAR';

  @override
  String get radioPosterScanStationCaption => 'PUNCH MATRIX · RS-ECC';

  @override
  String get radioPosterOnAirBadge => 'ON AIR';

  @override
  String get settingsImportPosterTitle => 'Importar póster de radio';

  @override
  String get settingsImportPosterSubtitle => 'Decodificar desde tu galería';

  @override
  String get radioWriteSongTitle => 'Escribir una canción';

  @override
  String get radioStartSingingAction => 'Cantar ahora';

  @override
  String get radioGuideVerseHint => 'Describe la escena y el ánimo…';

  @override
  String get radioGuideChorusHint => 'El estribillo principal…';

  @override
  String get radioAddIntroAction => '+ Intro';

  @override
  String get radioAddVerseAction => '+ Estrofa';

  @override
  String get radioAddPreChorusAction => '+ Pre-estribillo';

  @override
  String get radioAddChorusAction => '+ Estribillo';

  @override
  String get radioAddBridgeAction => '+ Puente';

  @override
  String get radioAddInterludeAction => '+ Interludio';

  @override
  String get radioAddOutroAction => '+ Final';

  @override
  String get radioOnboardingPickTitle => 'Elige una emisora';

  @override
  String get radioOnboardingSelectedTag => 'Elegida';

  @override
  String get radioOnboardingLoadStation => 'Cargar emisora';

  @override
  String get radioThermalCooldownBlocked => 'Equipo caliente · Enfriando';

  @override
  String get radioThermalSwitchCached => 'Cambiar a emisora en caché';

  @override
  String radioLyricEstimateDuration(String duration) {
    return '~$duration';
  }

  @override
  String radioLyricEstimateOverCapacity(String duration) {
    return '~$duration · letra larga';
  }

  @override
  String radioLyricEstimateOverCombinedBudget(String duration) {
    return '~$duration · texto muy largo';
  }

  @override
  String get radioPromptBudgetOverWarning =>
      'Descripción larga; podría recortarse';

  @override
  String get radioCombinedTextBudgetWarning =>
      'Descripción y letra superan el límite; podría recortarse';

  @override
  String radioLyricLiveAudioPlayingHint(String station) {
    return '$station sonando · sigue escribiendo';
  }

  @override
  String get radioPinLyricResingTooltip => 'Fijar letra para volver a cantar';

  @override
  String get radioLockLyricTooltip => 'Fijar esta canción';

  @override
  String get radioUnlockLyricTooltip => 'Desbloquear a radio';

  @override
  String get radioLyricDraftTag => 'Borrador';

  @override
  String get radioLyricCloseDialogTitle => '¿Guardar borrador?';

  @override
  String get radioLyricCloseDialogHint =>
      'Los borradores son privados y no sonarán al azar en la radio';

  @override
  String get radioLyricSaveAsDraft => 'Guardar borrador';

  @override
  String get radioLyricDiscardAction => 'Eliminar';

  @override
  String get closeTooltip => 'Cerrar';

  @override
  String get radioDeleteLyricTooltip => 'Eliminar letra';

  @override
  String get radioWaveformSemantics => 'Forma de onda de audio';

  @override
  String get readingLanguageSheetTitle => 'Idioma de lectura';

  @override
  String get readingLanguageTooltip => 'Cambiar idioma de lectura';

  @override
  String readingLanguageFallbackNotice(
    String unsupportedLang,
    String fallbackLang,
  ) {
    return 'El modelo actual no admite $unsupportedLang. Se cambió a $fallbackLang.';
  }

  @override
  String get modelInfoLanguagesLabel => 'Idiomas';

  @override
  String modelLanguageCount(int count) {
    return '$count idiomas';
  }

  @override
  String readingLanguageCountSummary(int count) {
    return 'El modelo actual admite $count idiomas';
  }

  @override
  String unlistedLanguageCustomHint(String language) {
    return 'Aún no hay ejemplo integrado para $language. Escribe un texto personalizado para probar.';
  }

  @override
  String get unlistedLanguageCustomAction => 'Escribir texto';

  @override
  String get radioMyFavoritesTitle => 'Mis favoritos';

  @override
  String get radioStationPlaylistSection => 'Lista de la emisora';

  @override
  String get radioNowPlayingBadge => 'Reproduciendo';

  @override
  String get radioPlaylistPausedBadge => 'En pausa';

  @override
  String get radioPlaylistLiveTag => 'Ahora';

  @override
  String get radioPlaylistCacheNote =>
      'Las pistas sin guardar se guardan hasta las últimas 24';

  @override
  String get radioPlaylistEmptyHint => 'Aún no hay pistas en esta emisora';

  @override
  String get radioPlaylistBackTooltip => 'Volver a la lista';

  @override
  String get radioUnfavoriteTrackTooltip => 'Quitar de favoritos';

  @override
  String radioPlaylistTrackCount(int count) {
    return '$count pistas';
  }
}
