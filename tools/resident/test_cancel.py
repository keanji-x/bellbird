"""Exercise the patched Kotlin stop and detach sections on the JVM, with a fake JNI."""
from pathlib import Path
import os
import subprocess
import tempfile

here = Path(__file__).resolve().parent
package = Path('app/android/app/src/main/kotlin/io/bellbird/tts')
source = here.parents[1] / package


def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def extract(src, name, lock):
    stop = src.split('fun ' + name + '(', 1)[1].split('\n    }', 1)[0]
    stop = stop.split('{', 1)[1].split('        if (emitIdle)', 1)[0]
    detach = src.split('} finally {', 1)[1].split('synchronized(' + lock + ') {', 1)[1]
    detach = detach.split('\n                }' if name == 'stop' else '\n            }', 1)[0]
    assert 'activeCancelToken = 0L' in detach and 'nativeCancel(' in stop
    return f"""
class {name}Case {{
    val {lock} = Any()
    val generation = java.util.concurrent.atomic.AtomicInteger()
    var activeCancelToken = 1L
    var activeTrack: AudioTrack? = null
    fun stopNow() {{
        {stop}
    }}
    fun finish() {{
        val cancelToken = 1L
        val track: AudioTrack? = null
        synchronized({lock}) {{
            {detach}
        }}
        EngineBridge.freed = true
    }}
}}
"""


with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)
    code = (here / 'CancelHarness.kt').read_text()
    for cls, name, lock in [('BellbirdTtsService', 'onStop', 'cancelLock'),
                            ('speech/PreviewPlayer', 'stop', 'stateLock')]:
        code += extract((source / (cls + '.kt')).read_text(), name, lock)
    (path / 'Test.kt').write_text(code)
    if 'KOTLIN_LIB' in os.environ:
        lib = Path(os.environ['KOTLIN_LIB'])
        stdlib = next(lib.glob('kotlin-stdlib-[0-9]*.jar'))
        run('java', '-cp', f'{lib}/*', 'org.jetbrains.kotlin.cli.jvm.K2JVMCompiler',
            '-no-stdlib', '-no-reflect', '-cp', stdlib, 'Test.kt', '-d', 'out', cwd=tmp)
        run('java', '-cp', f'out:{stdlib}', 'TestKt', cwd=tmp, timeout=60)
    else:
        run('kotlinc', 'Test.kt', '-include-runtime', '-d', 'test.jar', cwd=tmp)
        run('java', '-jar', 'test.jar', cwd=tmp, timeout=60)
