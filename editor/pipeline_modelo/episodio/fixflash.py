"""python fixflash.py video quadro_ini:n ...  -> congela n quadros (defeito de zoom de 1-4 quadros) repetindo o anterior"""
import sys,subprocess,os,shutil
f=sys.argv[1];t=f+'.tmp.mp4';fc='';lab='0:v'
for i,r in enumerate(sys.argv[2:]):
    a,n=map(int,r.split(':'));fc+=f"[{lab}]split[a{i}][b{i}];[a{i}][b{i}]freezeframes=first={a}:last={a+n-1}:replace={a-1}[x{i}];";lab=f'x{i}'
subprocess.run(['ffmpeg','-y','-v','error','-i',f,'-filter_complex',fc.rstrip(';'),'-map',f'[{lab}]','-map','0:a','-r','30','-c:v','libx264','-preset','medium','-crf','13','-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:a','copy',t],check=True)
os.replace(t,f);print('ok')
