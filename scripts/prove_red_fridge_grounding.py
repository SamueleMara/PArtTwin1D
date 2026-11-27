"""Recompute grounding evidence from active simulator config and preserved baseline."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import yaml
from PIL import Image,ImageDraw,ImageFont
from parttwin1d.config import load_config
from parttwin1d.assets.background import object_support_face,table_height

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--repo',type=Path,default=Path('/home/samuelemara/PArtTwin1D'))
parser.add_argument('--output',type=Path)
a=parser.parse_args();root=a.repo;out=a.output or root/'outputs/red_fridge_background_grounding_evidence'
config=root/'configs/real/red_fridge_doosan.yaml';backup=root/'configs/real/red_fridge_doosan.before_floor_plane.yaml'
cfg=load_config(config);prior=load_config(backup)
receipt=json.loads((root/'configs/real/red_fridge_background_grounding.json').read_text())
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
 return h.hexdigest()
old=yaml.safe_load(backup.read_text());new=yaml.safe_load(config.read_text())
assert {k:v for k,v in old.items() if k!='background'}=={k:v for k,v in new.items() if k!='background'}
for p,digest in receipt['protected_source_sha256'].items():assert sha(p)==digest,p
face=object_support_face(cfg.urdf,cfg.T_world_root);centre=np.array(face['point']);corners=np.array(face['corners']);normal=np.array(face['normal'])
proof={}
for label,scene in [('before',prior),('after',cfg)]:
 fit=table_height(scene.background.ply,scene.background.T_world_ply,centre[:2],radius=.5,z_range=(centre[2]-.15,centre[2]+.15))
 n=np.array(fit['normal']);point=np.array([*centre[:2],fit['z']]);dist=(corners-point)@n
 proof[label]=dict(plane_refit=fit,corner_signed_distances_mm=(dist*1000).tolist(),max_abs_corner_distance_mm=float(abs(dist).max()*1000),normal_difference_deg=float(np.degrees(np.arccos(np.clip(n@normal,-1,1)))),height_difference_mm=float((fit['z']-centre[2])*1000))
print(json.dumps(proof,indent=2),flush=True)
assert proof['after']['max_abs_corner_distance_mm']<3
assert proof['after']['normal_difference_deg']<.5
assert proof['after']['max_abs_corner_distance_mm']<proof['before']['max_abs_corner_distance_mm']
# Verify that the real GPU renderer used the same non-background link poses and camera matrices.
renders={key:json.loads((out/key/'report.json').read_text()) for key in ['before','after']}
for key in ['joint','q_start','q_end','frames','gaussians']:
 assert renders['before'][key]==renders['after'][key],key
for before,after in zip(renders['before']['sequence'],renders['after']['sequence']):
 for key in ['q','T_world_link']:
  np.testing.assert_equal(before[key],after[key])
for cam in ['cam_001','cam_002']:
 for key in ['K','T_world_camera_c2w_opencv']:
  np.testing.assert_equal(renders['before']['cameras'][cam][key],renders['after']['cameras'][cam][key])
fontpath='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
font=ImageFont.truetype(fontpath,19);small=ImageFont.truetype(fontpath,14)
rows=[]
for cam in ['cam_001','cam_002']:
 for frame,q in [('0000',0),('0001',.833493)]:
  images=[Image.open(out/key/cam/(frame+'_rgb.png')).convert('RGB') for key in ['before','after']]
  canvas=Image.new('RGB',(1280,520),'white');draw=ImageDraw.Draw(canvas)
  for i,(label,im) in enumerate(zip(['PRIMA: solo altezza','DOPO: piano del tavolo allineato'],images)):
   canvas.paste(im,(i*640,40));draw.text((i*640+12,8),f'{cam}, q={q:.3f} — {label}',fill='black',font=font)
  canvas.save(out/f'comparison_{cam}_{frame}.png');rows.append((cam,frame,q))
# Show the contact area at the same pixel crop before and after, without warping either image.
for cam in cfg.cameras:
 if cam.name not in ['cam_001','cam_002']:continue
 W=np.linalg.inv(cam.T_world_camera);local=corners@W[:3,:3].T+W[:3,3];uv=local@cam.K.T;uv=uv[:,:2]/uv[:,2:]
 x0=max(0,int(np.floor(uv[:,0].min()))-30);x1=min(640,int(np.ceil(uv[:,0].max()))+30)
 y0=max(0,int(np.floor(uv[:,1].min()))-35);y1=min(480,int(np.ceil(uv[:,1].max()))+35)
 if x1<=x0 or y1<=y0:continue
 canvas=Image.new('RGB',(1280,480),'white');draw=ImageDraw.Draw(canvas)
 overlays=Image.new('RGB',(1280,510),'white');odraw=ImageDraw.Draw(overlays)
 def project(points):
  local=np.asarray(points)@W[:3,:3].T+W[:3,3]
  pixel=local@cam.K.T
  return pixel[:,:2]/pixel[:,2:]
 for i,key in enumerate(['before','after']):
  original=Image.open(out/key/cam.name/'0000_rgb.png').convert('RGB')
  annotated=original.copy();painter=ImageDraw.Draw(annotated)
  table=proof[key]['plane_refit'];n=np.array(table['normal'])
  table_corners=corners.copy()
  table_corners[:,2]=table['z']-(corners[:,:2]-centre[:2])@n[:2]/n[2]
  for vertices,color in [(table_corners,'#f59e0b'),(corners,'#00e5ff')]:
   polygon=[tuple(v) for v in project(vertices[[0,1,3,2,0]])]
   painter.line(polygon,fill=color,width=2)
  for target,source in [(canvas,original),(overlays,annotated)]:
   im=source.crop((x0,y0,x1,y1))
   scale=min(620/im.width,390/im.height)
   im=im.resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.BICUBIC)
   target.paste(im,(i*640+(640-im.width)//2,65))
  title=f'{cam.name}: {"PRIMA" if i==0 else "DOPO"} — zona di appoggio'
  draw.text((i*640+12,8),title,fill='black',font=font)
  odraw.text((i*640+12,8),title,fill='black',font=font)
  odraw.text((i*640+12,38),'Ciano: pavimento frigo (URDF). Arancio: piano tavolo rifittato.',fill='black',font=small)
 canvas.save(out/f'contact_{cam.name}.png')
 overlays.save(out/f'contact_geometry_{cam.name}.png')
metrics=dict(status='PASS',geometry=proof,source_assets_sha256_unchanged=True,non_background_config_unchanged=True,actual_gpu_render_camera_and_link_poses_unchanged=True,render_reports=['before/report.json','after/report.json'],scope='Model geometry and real gsplat rendering. Plane refits reuse the same Gaussian data; they are not independent surveyed measurements.')
(out/'proof.json').write_text(json.dumps(metrics,indent=2)+'\n')
html='''<!doctype html><meta charset="utf-8"><title>Dimostrazione: appoggio frigorifero</title><style>body{max-width:1350px;margin:30px auto;padding:0 16px;font:17px system-ui}img{max-width:100%;border:1px solid #ccc}td,th{padding:8px 16px;border-bottom:1px solid #ddd}.note{background:#fff1d6;padding:14px}</style><h1>Frigorifero fisso, background corretto</h1><p>Rendering reali GPU gsplat: stesse camere, stessi parametri intrinseci, stesse pose dei link e stessi valori del giunto. Cambia solo la trasformazione del background.</p>'''
html+='<table><tr><th>Controllo geometrico</th><th>Prima</th><th>Dopo</th></tr>'
for key,title,unit in [('max_abs_corner_distance_mm','Massima distanza dei 4 vertici dal tavolo','mm'),('normal_difference_deg','Differenza fra le normali','°'),('height_difference_mm','Differenza di quota al centro','mm')]:html+=f'<tr><td>{title}</td><td>{proof["before"][key]:.3f} {unit}</td><td>{proof["after"][key]:.3f} {unit}</td></tr>'
html+='</table><p><a href="proof.json">Numeri e verifiche riproducibili</a> · <a href="before/report.json">Rendering precedente</a> · <a href="after/report.json">Rendering aggiornato</a></p>'
for cam in ['cam_001','cam_002']:
 html+=f'<h2>{cam}: zona di appoggio</h2><p>Rendering con overlay geometrico esplicito:</p><img src="contact_geometry_{cam}.png"><p>Stesso rendering senza overlay:</p><img src="contact_{cam}.png">'
 for frame in ['0000','0001']:html+=f'<img src="comparison_{cam}_{frame}.png">'
html+='<p class="note">Questa è una verifica del modello ricostruito: la faccia inferiore viene dalla geometria collisionale stimata del frigorifero. Il rifit del tavolo usa gli stessi Gaussiani, non misure fisiche indipendenti. Il rumore e lo spessore del background restano visibili. Nessuna calibrazione RGB-D/EE è stata modificata.</p>'
(out/'index.html').write_text(html)
print('Evidence written:',out,flush=True)
