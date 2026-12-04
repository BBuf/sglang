"""Verify an SR service's complete decoded RGB sequence and PCM payload against its paired run."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

def digest(path):
    def read(args):
        return subprocess.check_output(args)
    info = json.loads(read(['ffprobe','-v','error','-show_streams','-of','json',str(path)]))
    streams = {s['codec_type']:s for s in info['streams']}
    assert {'audio','video'} <= streams.keys(), 'missing audio/video stream'
    v,a=streams['video'],streams['audio']
    frame_output = read(['ffmpeg','-v','error','-i',str(path),'-map','0:v:0','-an','-pix_fmt','rgb24',
                         '-f','framehash','-hash','sha256','-']).decode()
    frames = [line.rsplit(',',1)[1].strip() for line in frame_output.splitlines() if line and line[0]!='#']
    assert len(frames)==int(v['nb_frames']) and all(re.fullmatch('[0-9a-f]{64}',f) for f in frames)
    pcm = read(['ffmpeg','-v','error','-i',str(path),'-map','0:a:0','-vn','-f','s32le','-'])
    assert pcm
    return {'rgb24_frames':frames, 'pcm_sha256':hashlib.sha256(pcm).hexdigest(), 'pcm_bytes':len(pcm),
            'audio_channels':a['channels'],'sample_rate':a['sample_rate'],
            'video_dimensions':[v['width'],v['height']],'rate':v['avg_frame_rate']}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('main',type=Path);p.add_argument('candidate',type=Path)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    left,right=digest(a.main),digest(a.candidate)
    report={'main':left,'candidate':right,'equal':left==right}
    a.out.write_text(json.dumps(report,indent=2)+'\n')
    if left!=right:raise SystemExit('different decoded RGB, PCM or media geometry')
    print(f"equal across {len(left['rgb24_frames'])} frames and {left['pcm_bytes']} PCM bytes")
