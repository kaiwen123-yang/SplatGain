"""Build independently resumable segments, then mux a single full-HD MP4."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
import wave
import numpy as np
import cv2
from experiments.v3b_show_film import Film,under
from experiments.v3b_show import fonts,FPS,W,H,ffmpeg,verify,AQUA,LINE

CHAPTERS=['intro','tracking','room','maps','guard','loop','models','tradeoff','timing','deadline','last']


def narration(f,i):
    clips=[]
    starts=[]
    for j in [2*i,2*i+1]:
        with wave.open(str(f.out/'voice'/f'{j:02d}.wav')) as w:
            rate=w.getframerate()
            assert w.getnchannels()==1 and w.getsampwidth()==2 and rate==22050
            sound=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype('f')
            active=np.flatnonzero(np.abs(sound)>40)
            sound=sound[:active[-1]+int(.15*rate)]
            sound*=min(2.,25900./np.max(abs(sound)))
            clips.append(np.zeros(int(rate*(.34 if j%2 else .5)),dtype='f'))
            starts.append(sum(map(len,clips))/rate)
            clips.append(sound)
    sound=np.concatenate(clips)
    count=int(np.ceil((len(sound)/rate+(.6 if i!=10 else 2.6))*FPS))
    return count,starts[1],np.pad(sound,(0,round(count*rate/FPS)-len(sound))).astype('<i2')


def compose(f,i,j,count,split):
    progress=j/(count-1)
    if i==10:
        return f.table
    im,p=getattr(f,CHAPTERS[i])(progress)
    under(im,p,f.labels[2*i+int(j/FPS>=split-.12)])
    p.rectangle((0,H-7,W,H),fill=LINE)
    p.rectangle((0,H-7,int((i+progress)*W/10),H),fill=AQUA)
    return im


def render(f,i,force=False):
    folder=f.out/'build'
    folder.mkdir(exist_ok=True)
    count,split,_=narration(f,i)
    path=folder/f'part{i:02d}.mp4'
    if path.is_file() and not force:
        if verify(path)['frames']!=count:
            raise ValueError('changed timing, rebuild segment')
        return
    tmp=folder/f'part{i:02d}.pending.mp4'
    cmd=[ffmpeg(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
         '-r',str(FPS),'-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','17',
         '-threads','3','-pix_fmt','yuv420p','-colorspace','bt709','-vf',
         'scale=out_color_matrix=bt709','-g',str(2*FPS),str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for j in range(count):
            im=compose(f,i,j,count,split)
            proc.stdin.write(im.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('encoding error')
    meta=verify(tmp)
    if meta['frames']!=count or (meta['width'],meta['height'])!=(W,H):
        raise ValueError('incomplete chapter')
    tmp.replace(path)
    print('verified',path.name,count,flush=True)


def finish(f):
    folder=f.out/'build'
    clips=[]
    records=[]
    n=0
    for i,title in enumerate(CHAPTERS):
        count,_,samples=narration(f,i)
        clips.append(samples)
        records.append(f"file 'part{i:02d}.mp4'")
        print(title,round(n/FPS,2),flush=True)
        n+=count
    (folder/'segments.txt').write_text('\n'.join(records)+'\n',encoding='ascii')
    with wave.open(str(folder/'speech.wav'),'wb') as w:
        w.setparams((1,2,22050,0,'NONE','not compressed'))
        w.writeframes(np.concatenate(clips).tobytes())
    target=f.out/'SplatGain-v3-highlights.mp4'
    pending=folder/'muxed.mp4'
    subprocess.run([ffmpeg(),'-y','-v','error','-f','concat','-safe','0','-i',str(folder/'segments.txt'),
                    '-i',str(folder/'speech.wav'),'-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac',
                    '-b:a','128k','-movflags','+faststart',str(pending)],check=True)
    meta=verify(pending)
    if meta['frames']!=n or abs(meta['rate']-FPS)>.01:
        raise ValueError('length mismatch')
    audio=subprocess.check_output([ffmpeg(),'-v','error','-i',str(pending),'-map','0:a:0',
                                   '-f','s16le','-ar','22050','-ac','1','-'])
    if abs(len(audio)/44100-n/FPS)>.1:
        raise ValueError('audio out of sync')
    pending.replace(target)
    f.table.save(f.out/'SplatGain-v3-results.png')
    print(meta)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--fonts',type=Path,required=True)
    p.add_argument('--base',type=Path,default=Path('work/v3b'))
    p.add_argument('--segments',nargs='+',type=int,default=range(11))
    p.add_argument('--force',action='store_true')
    p.add_argument('--finish',action='store_true')
    a=p.parse_args()
    fonts(a.fonts)
    cv2.setNumThreads(1)
    f=Film(a.base)
    for i in a.segments:
        render(f,i,a.force)
    if a.finish:
        finish(f)
