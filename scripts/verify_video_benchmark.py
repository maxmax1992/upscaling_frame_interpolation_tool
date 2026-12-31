"""Verify a complete benchmark export independently of the browser's stats.

python3 scripts/verify_video_benchmark.py SOURCE.mp4 OUTPUT.mp4 STATS.json REPORT.json
Checks every video PTS, packet count, complete software decode, unchanged audio
payload/timestamps, output dimensions, and the whole-job realtime target.
"""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def probe(path, *options):
    return json.loads(subprocess.check_output(['ffprobe', '-v', 'error', *options, '-of', 'json', str(path)]))


def packets(path, kind):
    return probe(path, '-select_streams', kind, '-show_packets', '-show_data_hash', 'sha256')['packets']


def verify(source, output, stats_path, report_path):
    stats=json.loads(stats_path.read_text())
    src=probe(source,'-show_streams','-show_format','-count_packets')
    sv=next(s for s in src['streams'] if s['codec_type']=='video')
    dst=probe(output,'-select_streams','v:0','-show_streams')['streams'][0]
    rate=Fraction(dst['r_frame_rate']);src_rate=Fraction(sv['r_frame_rate'])
    count=int(sv['nb_read_packets']);expected=(count*rate/src_rate).__ceil__()
    vp=packets(output,'v:0');tb=Fraction(dst['time_base'])
    timestamps=sorted(Fraction(p['pts'])*tb for p in vp)
    assert len(vp)==expected==stats['frames'], (len(vp),expected,stats['frames'])
    assert rate==Fraction(60000,1001), rate
    assert (dst['width'],dst['height'])==(3840,1608)
    assert all(abs(t-Fraction(i)/rate)<=tb for i,t in enumerate(timestamps)), 'Video timestamps drift'
    ap,bp=packets(source,'a:0'),packets(output,'a:0')
    assert [p['data_hash'] for p in ap]==[p['data_hash'] for p in bp], 'Audio payload changed'
    audio_delta=max(abs(float(a['pts_time'])-float(b['pts_time'])) for a,b in zip(ap,bp))
    assert audio_delta<=.00005, audio_delta
    decoded=subprocess.run(['ffmpeg','-v','error','-xerror','-threads','4','-i',str(output),'-map','0:v:0',
                            '-progress','pipe:1','-nostats','-f','null','-'],capture_output=True,text=True,check=True)
    frames=[int(line.split('=')[1]) for line in decoded.stdout.splitlines() if line.startswith('frame=')]
    assert frames[-1]==expected, frames[-1]
    assert not decoded.stderr.strip(), decoded.stderr
    source_seconds=float(src['format']['duration']);elapsed=stats.get('readySecs',stats['totalSecs'])
    report=dict(source=str(source),output=str(output),sourceSeconds=source_seconds,totalSeconds=elapsed,
                realTime=source_seconds/elapsed,targetMet=elapsed<=source_seconds,
                frames=expected,sourceFrames=count,fps=str(rate),width=dst['width'],height=dst['height'],
                everyVideoTimestamp='pass',fullDecode='pass',audioPackets=len(ap),audioPayloadsUnchanged=True,
                maxAudioTimestampDifferenceSeconds=audio_delta,bytes=output.stat().st_size,
                sha256=hashlib.file_digest(output.open('rb'),'sha256').hexdigest())
    report_path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    assert report['targetMet'], 'End-to-end realtime target not met'


if __name__=='__main__':
    verify(*(Path(p) for p in sys.argv[1:]))
