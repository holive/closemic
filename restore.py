#!/usr/bin/env python3
"""Combinado C · ClearVoice → perfil adaptativo → Sala Plus → Timbre C."""
import argparse
from contextlib import contextmanager
from time import monotonic
import math
import os
from pathlib import Path
import tempfile

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

import master
from restoration import cache
from restoration.engines import engine, MetalError, select_device, WEIGHTS

LAB = Path(__file__).resolve().parent.parent / 'Podcast' / 'Lab'
DEFAULT_MIX = .85
PRE_LEVEL = -18.6  # mono input loudness of the one-minute Adobe reference


@contextmanager
def stage(label):
    start = monotonic()
    yield
    print(f'{label} · {monotonic() - start:.2f} s', flush=True)


def convert(data, src, dst):
    if src == dst:
        return data
    div = math.gcd(src, dst)
    return resample_poly(data, dst // div, src // div)


def render(source, output, process, name):
    """Bound memory use, preserve the clock, and join chunks inside the overlap."""
    started = monotonic()
    rate = process.rate
    with sf.SoundFile(source) as file, sf.SoundFile(
            output, 'x', samplerate=rate, channels=1, subtype='FLOAT') as writer:
        src = file.samplerate
        length = (len(file) * rate + src // 2) // src
        if not length:
            raise ValueError('Empty input')
        previous, carry = 0, None
        step = 8 * rate
        for start in range(0, length, step):
            left = max(0, start - rate)
            right = min(length, start + step + rate)
            file.seek(left * src // rate)
            count = (right - left) * src // rate if right < length else -1
            x = file.read(count, dtype='float32', always_2d=True).mean(axis=1)
            x = convert(x, src, rate)[:right-left]
            if len(x) != right-left or not np.isfinite(x).all():
                raise ValueError(f'Invalid input at {start / rate:.2f}s')
            y = np.zeros_like(x) if np.max(np.abs(x)) < 1e-7 else process(x)
            if len(y) != len(x) or not np.isfinite(y).all():
                raise ValueError(f'Invalid output at {start / rate:.2f}s')
            cut = min(start + step, length)
            if name == 'resemble' and cut + rate // 2 < length:
                # The neural vocoder can change phase. Prefer a pause for each edit.
                positions = np.arange(cut - rate // 2, cut + rate // 2, rate // 100)
                radius = int(.03 * rate)
                cut = int(min(positions, key=lambda t: np.mean(
                    x[t-left-radius:t-left+radius] ** 2)))
            fade = int(.03 * rate) if name == 'resemble' else rate // 5
            block = y[previous-left:cut-left].copy()
            if carry is not None:
                if len(carry) not in (0, fade):
                    raise ValueError('Invalid overlap')
                weight = np.linspace(0, 1, len(carry))
                blended = carry * (1 - weight) + y[previous-left-len(carry):previous-left] * weight
                writer.write(blended)
            if cut == length:
                writer.write(block)
            else:
                writer.write(block[:-fade])
                carry = block[-fade:].copy()
            previous = cut
            if start == 0 or cut == length or (start // step) % 10 == 0:
                eta = (monotonic() - started) * (length - cut) / cut
                print(f'{name}  {cut / rate:.1f} / {length / rate:.1f} s'
                      f' · faltam ~{eta:.0f} s nesta etapa', flush=True)
        if writer.tell() != length:
            raise ValueError('Duration changed in restoration')


def match_input(path, output):
    # A fixed pre-master reference prevents accidental differences in compression.
    loudness, _ = master.measure(path)
    if loudness <= -69:
        raise ValueError('Insufficient signal')
    gain = min(18, PRE_LEVEL - loudness)
    master.run(*master.FF, '-v', 'error', '-i', path, '-af', f'volume={gain:.1f}dB',
               '-ar', '48000', '-ac', '1', '-c:a', 'pcm_f32le', '-rf64', 'auto', output)


def speech_level(path):
    """95th percentile of 50 ms RMS, falling back to active frames for sparse speech."""
    levels = []
    with sf.SoundFile(path) as src:
        for block in src.blocks(blocksize=10 * src.samplerate, dtype='float32', always_2d=True):
            x = convert(block.mean(axis=1), src.samplerate, 48000)
            if len(x) < 2400:
                if levels:
                    break
                x = np.pad(x, (0, 2400 - len(x)))
            levels.append(np.sqrt(np.mean(x[:len(x)//2400*2400].reshape(-1, 2400)**2, axis=1)))
    rms = np.concatenate(levels)
    level = np.percentile(rms, 95)
    if level < 1e-6:
        active = rms[rms >= 1e-6]
        if not len(active):
            raise ValueError('Sinal insuficiente.')
        level = np.percentile(active, 95)
    return level


def blend_voice(source, clean, output, mix):
    """Match speech levels, then blend before the level-sensitive profile."""
    gain = speech_level(source) / speech_level(clean)
    with sf.SoundFile(source) as src, sf.SoundFile(
            output, 'w', 48000, 1, subtype='FLOAT', format='RF64') as dst:
        for block in sf.blocks(clean, blocksize=480000, dtype='float32'):
            wet = block * gain
            if mix == 1:
                dst.write(wet)
                continue
            # Whole-second boundaries keep resampling aligned. Include context
            # on both sides to avoid filter transients at ten-second joins.
            second = dst.tell() // 48000
            left = max(0, second - 1)
            src.seek(left * src.samplerate)
            data = src.read((second + 11 - left) * src.samplerate,
                            dtype='float32', always_2d=True).mean(axis=1)
            offset = (second - left) * 48000
            dry = convert(data, src.samplerate, 48000)[offset:offset + len(block)]
            if len(dry) != len(block):
                raise ValueError('Duração incompatível na mistura do ClearVoice.')
            dst.write(mix * wet + (1 - mix) * dry)


def clearvoice(source, output, models, device, cache_dir=None):
    selected = select_device(device)
    attempts = [selected]
    if selected == 'mps' and device == 'auto':
        attempts.append('cpu')
    for backend in attempts:
        entry = None
        if cache_dir is not None:
            try:
                entry = cache.cache_path(cache_dir, source, backend)
                if cache.valid(entry):
                    print(f'ClearVoice ({backend}) · cache reutilizado')
                    return entry
            except OSError as exc:
                print(f'Cache indisponível · {exc}')
                entry = None
        print(f'ClearVoice ({backend})', flush=True)
        try:
            with engine('clearvoice', models, backend) as process:
                render(source, output, process, 'clearvoice')
        except MetalError as exc:
            if device != 'auto' or backend != 'mps':
                raise
            print(f'Falha no Metal, reiniciando na CPU · {exc}', flush=True)
            output.unlink(missing_ok=True)
            continue
        if entry is not None:
            try:
                cache.publish(output, entry)
            except OSError as exc:
                print(f'Cache não gravado · {exc}')
        return output


def combinado(source, raw, args, tmp, mix):
    clear, matched, scaled = [tmp / n for n in ('clear.wav', 'clear-level.wav', 'scaled.wav')]
    profile_input = source
    if mix:
        with stage('ClearVoice'):
            clean = clearvoice(source, clear, args.models, args.device, args.cache_dir)
        with stage('Nível e mistura'):
            match_input(clean, matched)
            if clean == clear:
                clear.unlink()
            blend_voice(source, matched, scaled, mix)
            matched.unlink()
            profile_input = scaled
    with stage('Perfil adaptativo'), engine('profile', args.models) as eq:
        if args.adaptive_body:
            from restoration.profile import VoiceBody
            eq.body = VoiceBody()
        render(profile_input, raw, eq, 'profile')
    scaled.unlink(missing_ok=True)
    if args.adaptive_body:
        gains = eq.body.gains()
        print('Corpo · 80–120, 120–200, 200–320 Hz ·', np.round(gains, 2), 'dB')
        return gains


def main():
    started = monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('-o', '--output', type=Path)
    parser.add_argument('--engine', choices=['combinado', 'profile', *WEIGHTS], default='combinado')
    parser.add_argument('--device', choices=['auto', 'cpu', 'mps'], default='auto',
                        help='ClearVoice no Metal quando disponível, com retorno à CPU em auto')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--cache-dir', type=Path, default=LAB / '.cache' / 'clearvoice',
                       help='Cache local do ClearVoice no Combinado')
    group.add_argument('--no-cache', dest='cache_dir', action='store_const', const=None,
                       help='Ignorar o cache sem gravar uma nova cópia')
    parser.add_argument('--clearvoice-mix', type=float,
                        help='Proporção de ClearVoice no Combinado, de 0 a 1 (padrão 0.85)')
    parser.add_argument('--adaptive-body', action='store_true',
                        help='Reforço experimental de corpo por gravação no acabamento')
    parser.add_argument('--strength', type=float, help='Intensidade do Timbre C, de 0 a 1 (padrão 1)')
    parser.add_argument('--models', type=Path, default=LAB / 'models')
    parser.add_argument('--master', choices=['sala-plus', 'none'], default='sala-plus')
    parser.add_argument('--distant', action='append', metavar='START-END', default=[],
                        help='Treat distant speech within this range of seconds, using ClearVoice')
    args = parser.parse_args()
    if args.clearvoice_mix is not None and (args.engine != 'combinado'
                                            or not 0 <= args.clearvoice_mix <= 1):
        parser.error('Use --clearvoice-mix de 0 a 1 somente com o Combinado.')
    mix = DEFAULT_MIX if args.clearvoice_mix is None else args.clearvoice_mix
    if args.strength is not None and (args.engine != 'combinado' or args.master == 'none'
                                      or not 0 <= args.strength <= 1):
        parser.error('Use --strength de 0 a 1 com a master do Combinado.')
    if args.distant and args.engine != 'profile':
        parser.error('Use --distant with --engine profile')
    source = args.source.expanduser().absolute()
    suffix = '-Sala-Plus' if args.master == 'sala-plus' else '-restored'
    full = args.engine == 'combinado' and args.master != 'none'
    if args.adaptive_body and not full:
        parser.error('Use --adaptive-body com o Combinado e a master Sala Plus.')
    if full:
        suffix = '-Sala-Plus-Timbre-C'
        if args.adaptive_body:
            suffix += '-Corpo'
    dest = (args.output or source.with_name(f'{source.stem}-{args.engine}{suffix}.wav')).expanduser().absolute()
    if not source.is_file() or not dest.parent.is_dir() or dest.suffix.lower() != '.wav' or dest.exists():
        parser.error('Choose a readable source and a new WAV path in an existing folder.')
    with tempfile.TemporaryDirectory(dir=dest.parent) as directory:
        tmp = Path(directory)
        raw, matched = tmp / 'restored.wav', tmp / 'level.wav'
        if args.engine == 'combinado':
            body = combinado(source, raw, args, tmp, mix)
        elif args.engine == 'clearvoice':
            with stage('ClearVoice'):
                clearvoice(source, raw, args.models, args.device)
        else:
            with stage(args.engine), engine(args.engine, args.models) as process:
                render(source, raw, process, args.engine)
        if args.distant:
            from restoration.distant import correct
            with stage('Fala distante'):
                correct(source, raw, args.distant, args.models, convert, clearvoice, tmp, args.device)
        with stage('Referência de nível'):
            match_input(raw, matched)
        raw.unlink()
        if args.master == 'sala-plus':
            sala = tmp / 'sala.wav' if full else dest
            with stage('Sala Plus'):
                master.master(matched, sala, tmp)
            if full:
                from timbre import finish
                with stage('Timbre C'):
                    finish(sala, dest, 1 if args.strength is None else args.strength, body=body)
        else:
            os.link(matched, dest)
            print(dest)
    print(f'Total · {monotonic() - started:.2f} s')


if __name__ == '__main__':
    main()
