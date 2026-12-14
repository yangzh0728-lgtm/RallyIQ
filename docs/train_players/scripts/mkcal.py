"""mkcal.py KEY FIT_JSON VIDEO_1080 OUTDIR: probe.json + calibration.json (single segment, method manual) from a court_v1 fit."""
import sys,os,json,numpy as np,subprocess
k,fit,vid,out=sys.argv[1:5]; F=json.load(open(fit)); Hc=np.array(F['image_from_court']); H=np.linalg.inv(Hc); H/=H[2,2]
pr=json.loads(subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=r_frame_rate,nb_frames,width,height,codec_name','-of','json',vid],capture_output=True,text=True).stdout)['streams'][0]
a,b=pr['r_frame_rate'].split('/'); fps=int(a)/int(b); n=int(pr['nb_frames'])
vidid='vid_pl_'+k[-7:].replace('_','')
probe={'video_id':vidid,'filename':os.path.basename(vid),'fps':fps,'frame_count':n,'width':int(pr['width']),'height':int(pr['height']),'duration_ms':int(n/fps*1000),'codec':pr['codec_name'],'rotation':0,'variable_frame_rate':False}
C=[(0,0),(6.1,0),(6.1,13.4),(0,13.4)]; names=['near_left_corner','near_right_corner','far_right_corner','far_left_corner']
def img(c): p=Hc@np.array([c[0],c[1],1.0]); return [float(p[0]/p[2]),float(p[1]/p[2])]
seg={'start_frame':0,'end_frame':n-1,'homography':H.tolist(),'image_corners':[img(c) for c in C],
     'keypoints':[{'name':nm,'image':img(c),'court':list(c),'used_for_fit':True} for nm,c in zip(names,C)],'other_courts':[],'reprojection_error_px':0.0,
     'method':'manual','mirrored':False,'confidence':1.0,'status':'ok','notes':[f'court_v1 fit {fit}']}
os.makedirs(out,exist_ok=True)
json.dump(probe,open(f'{out}/probe.json','w')); json.dump({'schema_version':'0.2.0','video_id':vidid,'segments':[seg]},open(f'{out}/calibration.json','w'))
print(probe)
