"""Sharper AI 360 panoramas for the Majestic Princess explorer (tour 7622), on a CPU runner.

Two ways to make pano_ai/<id>.jpg at 4096x2048, both ending in a 4x Real-ESRGAN pass that wraps left/right:

  regen    SSD-1B (distilled SDXL, Apache-2.0) img2img from base/<id>.jpg - the venue rendered from the 3D model,
           so the room keeps its real layout - at 1536x768, convolutions patched to wrap horizontally (true 360).
  upscale  only the 4x pass, over prev/<id>.jpg (the earlier Stable Diffusion 1.5 picture at 1024x512).

Output: out/<mode>/<id>.jpg + out/<mode>/index.json (prompt, seed, model - provenance) + out/sheet_<mode>.jpg.
These are AI illustrations, never photos of the venue; the viewer says so on every one of them.

usage: python gen.py --mode regen|upscale|both --ids "piazza sanctuary" | all  [--shard i/n] [--strength .7] [--steps 26]
"""
import argparse, gc, json, os, time, types
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(os.cpu_count())
torch.set_grad_enabled(False)

WHAT = {  # what the place actually is, in the model's words
    'medical': 'ship medical center reception, clean white clinic waiting room with chairs',
    'gangway': 'ship embarkation lobby, wide corridor with security desk and carpet',
    'lotus': 'luxury spa reception, calm lounge with orchids, soft lighting, stone and wood',
    'enclave': 'thermal spa suite with a large hydrotherapy pool, heated stone loungers, mosaic tiles',
    'salon': 'beauty salon with styling chairs and mirrors',
    'shorex': 'shore excursions desk, travel counter with brochures and screens',
    'guestsvc': 'guest services reception, long polished wood front desk in a hotel lobby',
    'sabatinis': 'Italian trattoria restaurant, set tables with white linen, wine racks, warm lighting',
    'omalleys': 'traditional Irish pub, dark wood bar, brass taps, leather stools',
    'intlcafe': 'elegant cafe with pastry display counter and small round tables in an atrium',
    'piazza': 'grand three-storey ship atrium, sweeping spiral staircases, marble floor, glass balustrades, crystal chandelier',
    'shops5': 'duty-free boutique shops, glass display cases with jewellery and watches',
    'fcl': 'cruise sales lounge with consultation desks and armchairs',
    'symphony': 'large elegant main dining room, round tables with white linen, chandeliers',
    'theater': 'large theatre auditorium, rows of red velvet seats facing a wide stage with curtains',
    'arcade': 'video game arcade room with glowing arcade machines',
    'doubledown': 'casino cocktail bar, backlit bottles, leather bar stools',
    'casino': 'casino floor with slot machines and green felt gaming tables, patterned carpet',
    'bellinis': 'chic champagne bar overlooking an atrium, marble counter, velvet chairs',
    'alfredos': 'pizzeria restaurant with open kitchen and wood-fired oven, bistro tables',
    'artgallery': 'fine art gallery, paintings on white walls, spot lights',
    'concerto': 'large elegant dining room, round tables with white linen, wood panels',
    'chefstable': 'private chef table dining room surrounded by a curtain of light, one long table',
    'allegro': 'large elegant dining room, round tables with white linen, gold accents',
    'shops7': 'luxury boutique shops, perfume and fashion displays',
    'catch': 'seafood bistro restaurant, blue and white decor, set tables',
    'insider': 'information desk with screens in a ship corridor lounge',
    'sushi': 'sushi bar with counter seating and chefs counter, overlooking an atrium',
    'livecafe': 'coffee bar with pastries next to a small tv studio lounge',
    'live': 'television studio lounge with a small stage, cameras and sofa seating',
    'crown': 'steakhouse grill restaurant, dark wood, leather booths, open grill kitchen',
    'photo': 'photo gallery shop with walls of framed portrait prints and cameras',
    'vista': 'show lounge with a small stage, curved sofas and cocktail tables, big windows',
    'concierge': 'private concierge lounge, armchairs, coffee station, sea view windows',
    'meeting': 'small conference room with a long table and chairs',
    'saltydog': 'open deck burger grill counter beside a swimming pool',
    'slice': 'open deck pizza counter beside a swimming pool',
    'fountainbar': 'open deck pool bar with stools beside a swimming pool',
    'fountain': 'open top deck swimming pool with dancing fountains, rows of sun loungers, two decks of railings around',
    'mots': 'open top deck with a giant outdoor movie screen above a swimming pool, rows of loungers with red blankets',
    'seaview': 'open deck bar beside a glass-floor walkway over the sea',
    'seawalk': 'curved glass-floor walkway extending over the side of the ship, sea far below',
    'swirls': 'open deck ice cream counter beside a swimming pool',
    'bistro': 'bright buffet restaurant with food stations and window tables',
    'wfm': 'large buffet restaurant marketplace with food islands and sea view windows',
    'wakeview': 'aft deck bar beside an infinity pool looking over the ship wake',
    'conservatory': 'indoor pool lounge under a glass roof, wicker loungers, palm plants',
    'poolclub': 'indoor swimming pool under a glass roof with hot tubs and loungers',
    'pingpong': 'open deck with table tennis tables',
    'fitness': 'gym with treadmills and weight machines facing sea view windows',
    'beachhouse': 'teen lounge with sofas, game consoles and a juice bar',
    'lodge': 'kids club with mountain lodge theme, bean bags, games tables',
    'treehouse': 'colourful playroom for small children with forest theme, soft play, craft tables',
    'photostudio': 'portrait photo studio with backdrop and studio lights',
    'sanctuary': 'adults-only open deck retreat, white cabanas with curtains, padded sun loungers, potted palms, canvas shade sails',
    'court': 'open deck sports court with basketball hoop and high netting',
    'shuffle': 'open deck with shuffleboard courts painted on the teak floor',
    'greens': 'open top deck mini golf putting green with artificial turf',
}
NEG = 'text, letters, watermark, logo, signature, people, person, crowd, blurry, lowres, distorted, deformed, cartoon, 3d render, cgi, painting, seam, fisheye black border'


def prompt(v):
    top = not v['indoor'] and v['deck'] >= 16
    where = ('on the open top deck of a modern luxury cruise ship at sea, teak deck, white railings, blue sky with soft clouds, ocean horizon'
             if top else 'inside a modern luxury cruise ship, warm ambient lighting, polished wood and brass details, patterned carpet')
    return (f"360 degree equirectangular panorama photograph, {WHAT.get(v['id'], v['en'])}, {where}, "
            'photorealistic, sharp focus, highly detailed, professional travel photography, natural colours')


def seamless(model):
    """Every padded convolution wraps left-right (the picture is a full circle) and zero-pads top-bottom."""
    for m in model.modules():
        if isinstance(m, nn.Conv2d) and m.padding not in ((0, 0), 'valid') and not getattr(m, '_wrapped', False):
            py, px = m.padding

            def fwd(self, x, weight, bias, px=px, py=py):
                x = F.pad(x, (px, px, 0, 0), mode='circular')
                x = F.pad(x, (0, 0, py, py), mode='constant')
                return F.conv2d(x, weight, bias, self.stride, 0, self.dilation, self.groups)
            m._conv_forward = types.MethodType(fwd, m); m._wrapped = True


# ---------------------------------------------------------------- Real-ESRGAN x4 (RRDBNet), no basicsr needed
class RDB(nn.Module):
    def __init__(s, nf=64, gc=32):
        super().__init__()
        s.conv1 = nn.Conv2d(nf, gc, 3, 1, 1); s.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1); s.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        s.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1); s.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)

    def forward(s, x):
        r = lambda t: F.leaky_relu(t, .2)
        x1 = r(s.conv1(x)); x2 = r(s.conv2(torch.cat((x, x1), 1))); x3 = r(s.conv3(torch.cat((x, x1, x2), 1)))
        x4 = r(s.conv4(torch.cat((x, x1, x2, x3), 1))); x5 = s.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * .2 + x


class RRDB(nn.Module):
    def __init__(s):
        super().__init__(); s.rdb1 = RDB(); s.rdb2 = RDB(); s.rdb3 = RDB()

    def forward(s, x):
        return s.rdb3(s.rdb2(s.rdb1(x))) * .2 + x


class RRDBNet(nn.Module):
    def __init__(s):
        super().__init__()
        s.conv_first = nn.Conv2d(3, 64, 3, 1, 1); s.body = nn.Sequential(*[RRDB() for _ in range(23)]); s.conv_body = nn.Conv2d(64, 64, 3, 1, 1)
        s.conv_up1 = nn.Conv2d(64, 64, 3, 1, 1); s.conv_up2 = nn.Conv2d(64, 64, 3, 1, 1); s.conv_hr = nn.Conv2d(64, 64, 3, 1, 1); s.conv_last = nn.Conv2d(64, 3, 3, 1, 1)

    def forward(s, x):
        f = s.conv_first(x); f = f + s.conv_body(s.body(f))
        f = F.leaky_relu(s.conv_up1(F.interpolate(f, scale_factor=2, mode='nearest')), .2)
        f = F.leaky_relu(s.conv_up2(F.interpolate(f, scale_factor=2, mode='nearest')), .2)
        return s.conv_last(F.leaky_relu(s.conv_hr(f), .2))


def load_esrgan():
    net = RRDBNet()
    sd = torch.load(os.path.join(ROOT, 'weights', 'RealESRGAN_x4plus.pth'), map_location='cpu', weights_only=True)
    net.load_state_dict(sd.get('params_ema', sd.get('params', sd)), strict=True)
    return net.eval().to(memory_format=torch.channels_last)


def upscale4(img, net, tile=320, pad=16):
    """4x, in tiles. The picture is padded by wrapping left/right first, so the 360 seam stays invisible."""
    a = np.asarray(img.convert('RGB'), dtype=np.float32) / 255
    H, W = a.shape[:2]
    x = np.concatenate([a[:, -pad:], a, a[:, :pad]], 1)
    x = np.pad(x, ((pad, pad), (0, 0), (0, 0)), mode='edge')
    out = np.zeros((H * 4, W * 4, 3), dtype=np.float32)
    for y in range(0, H, tile):
        for xx in range(0, W, tile):
            th, tw = min(tile, H - y), min(tile, W - xx)
            t = torch.from_numpy(np.ascontiguousarray(x[y:y + th + 2 * pad, xx:xx + tw + 2 * pad])).permute(2, 0, 1)[None].contiguous(memory_format=torch.channels_last)
            o = net(t)[0].clamp(0, 1).permute(1, 2, 0).numpy()
            out[y * 4:(y + th) * 4, xx * 4:(xx + tw) * 4] = o[pad * 4:(pad + th) * 4, pad * 4:(pad + tw) * 4]
    return Image.fromarray((out * 255 + .5).astype(np.uint8))


def struct_mask(init, h, w, thr=2.5, k=33):
    """1 where the model render has something drawn, 0 where it is one flat colour (a bare ceiling or floor disc).

    The flat parts are what came out as dead beige bands: img2img at .7 keeps a flat colour flat. They are
    given more freedom instead (see the callback in main). Feathered, and wrapped left/right like everything here."""
    g = torch.from_numpy(np.asarray(init.convert('L'), dtype=np.float32))[None, None]
    p = k // 2

    def box(x):
        x = torch.cat([x[..., -p:], x, x[..., :p]], -1)
        x = F.pad(x, (0, 0, p, p), mode='replicate')
        return F.avg_pool2d(x, k, stride=1)
    sd = (box(g * g) - box(g) ** 2).clamp(min=0).sqrt()
    m = box(box((sd > thr).float()))
    return F.interpolate(m, size=(h, w), mode='area').clamp(0, 1)


def fill_bands(init, thr=2.0, edge=.2):
    """Stretch the drawn strip of a model render over its dead top and bottom bands.

    Many renders are a strip of room between two bands of one solid colour. Diffusion reads that as a letterboxed
    picture and keeps the bars (the atrium did, even with the flat parts set free). So the outer fifth of the strip
    is pulled out to the frame edge, eased so it joins the untouched middle without a kink: floor and ceiling are
    stretched like that in a real equirectangular picture anyway, and the bands get colour to grow from."""
    a = np.asarray(init, dtype=np.float32); H = a.shape[0]
    alive = np.nonzero(a.mean(2).std(1) >= thr)[0]
    if not len(alive): return init, 0.0
    y0, y1 = int(alive[0]), int(alive[-1]) + 1
    if y0 < 4 and H - y1 < 4: return init, 0.0
    h = y1 - y0; b = max(2.0, edge * h); src = np.arange(H, dtype=np.float32)
    if y0 >= 4:
        A = y0 + b; t = np.arange(int(A)) / A; src[:int(A)] = y0 + b * t ** (A / b)
    if H - y1 >= 4:
        A = (H - y1) + b; n = int(A); t = (np.arange(n)[::-1] + 1) / A; src[H - n:] = (y1 - 1) - b * t ** (A / b)
    src = src.clip(y0, y1 - 1); lo = np.floor(src).astype(int); hi = np.minimum(lo + 1, y1 - 1); f = (src - lo)[:, None, None]
    out = a[lo] * (1 - f) + a[hi] * f
    return Image.fromarray(out.clip(0, 255).astype(np.uint8)), float((y0 + H - y1) / H)


def finish(img, net, path):
    t = time.time()
    big = upscale4(img, net).resize((4096, 2048), Image.LANCZOS)
    big.save(path, quality=86, optimize=True, progressive=True)
    return time.time() - t


def sheet(mode, ids):
    """One picture to judge a run by: each venue's middle band, before over after-style, at 1536 wide."""
    rows = []
    for i in ids:
        p = os.path.join(ROOT, 'out', mode, i + '.jpg')
        if not os.path.exists(p): continue
        new = Image.open(p)
        old = Image.open(os.path.join(ROOT, 'prev', i + '.jpg')).resize((4096, 2048), Image.BICUBIC)
        # the same 100-degree-wide, full-resolution crop from the middle of each: what a viewer actually sees
        box = (1479, 700, 1479 + 1138, 700 + 640)
        row = Image.new('RGB', (1138 * 2 + 12, 640), 'white'); row.paste(old.crop(box), (0, 0)); row.paste(new.crop(box), (1150, 0)); rows.append(row)
    if not rows: return
    s = Image.new('RGB', (rows[0].width, sum(r.height + 12 for r in rows)), 'white')
    y = 0
    for r in rows: s.paste(r, (0, y)); y += r.height + 12
    s.save(os.path.join(ROOT, 'out', f'sheet_{mode}.jpg'), quality=88)
    full = []
    for i in ids:
        p = os.path.join(ROOT, 'out', mode, i + '.jpg')
        if not os.path.exists(p): continue
        row = Image.new('RGB', (1138 * 2 + 12, 569), 'white')
        row.paste(Image.open(os.path.join(ROOT, 'prev', i + '.jpg')).resize((1138, 569), Image.LANCZOS), (0, 0))
        row.paste(Image.open(p).resize((1138, 569), Image.LANCZOS), (1150, 0)); full.append(row)
    f = Image.new('RGB', (full[0].width, sum(r.height + 12 for r in full)), 'white')
    y = 0
    for r in full: f.paste(r, (0, y)); y += r.height + 12
    f.save(os.path.join(ROOT, 'out', f'sheet_full_{mode}.jpg'), quality=88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='both'); ap.add_argument('--ids', default='piazza sanctuary sabatinis'); ap.add_argument('--shard', default='0/1')
    ap.add_argument('--strength', type=float, default=.7); ap.add_argument('--steps', type=int, default=26); ap.add_argument('--guidance', type=float, default=6.5)
    ap.add_argument('--flat', type=float, default=.86, help='strength for the flat parts of the model render (0 = same as --strength)')
    ap.add_argument('--fill', type=int, default=0, help='1 = stretch the drawn strip over dead top/bottom bands of the model render first')
    ap.add_argument('--size', type=int, default=1536, help='diffusion width; height is half. Smaller only for a quick smoke test')
    a = ap.parse_args()
    V = {v['id']: v for v in json.load(open(os.path.join(ROOT, 'venues.json'), encoding='utf-8'))}
    ids = list(V) if a.ids.strip() == 'all' else [i for i in a.ids.split() if i in V]
    si, sn = map(int, a.shard.split('/')); ids = [i for k, i in enumerate(ids) if k % sn == si]
    modes = ['upscale', 'regen'] if a.mode == 'both' else [a.mode]
    print('ids', ids, 'modes', modes, 'threads', torch.get_num_threads(), flush=True)
    net = load_esrgan()

    if 'upscale' in modes:
        os.makedirs(os.path.join(ROOT, 'out', 'upscale'), exist_ok=True); idx = []
        for i in ids:
            dt = finish(Image.open(os.path.join(ROOT, 'prev', i + '.jpg')), net, os.path.join(ROOT, 'out', 'upscale', i + '.jpg'))
            idx.append({'id': i, 'model': 'Stable Diffusion 1.5 (img2img, seamless) + Real-ESRGAN x4'}); print('upscale', i, f'{dt:.0f}s', flush=True)
        json.dump(idx, open(os.path.join(ROOT, 'out', 'upscale', f'index_{si}.json'), 'w'), ensure_ascii=False, indent=1)
        sheet('upscale', ids)

    if 'regen' in modes:
        from diffusers import StableDiffusionXLImg2ImgPipeline, DPMSolverMultistepScheduler
        MODEL = 'segmind/SSD-1B'
        try: pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(MODEL, torch_dtype=torch.float32, variant='fp16', use_safetensors=True)
        except Exception as e: print('no fp16 variant:', str(e)[:200]); pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(MODEL, torch_dtype=torch.float32, use_safetensors=True)
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
        pipe.set_progress_bar_config(disable=True)
        # the prompts first, then the two text encoders go: they are a third of the memory and are not needed again
        emb = {}
        for i in ids:
            emb[i] = pipe.encode_prompt(prompt=prompt(V[i]), negative_prompt=NEG, device='cpu', num_images_per_prompt=1, do_classifier_free_guidance=True)
        pipe.text_encoder = None; pipe.text_encoder_2 = None; gc.collect()
        seamless(pipe.unet); seamless(pipe.vae)
        pipe.unet.to(memory_format=torch.channels_last)
        os.makedirs(os.path.join(ROOT, 'out', 'regen'), exist_ok=True); idx = []
        for i in ids:
            t = time.time(); seed = sum(map(ord, i)) * 7919 % 100000
            init = Image.open(os.path.join(ROOT, 'base', i + '.jpg')).convert('RGB').resize((a.size, a.size // 2), Image.LANCZOS)
            init, dead = fill_bands(init) if a.fill else (init, 0.0)
            pe, ne, ppe, npe = emb[i]
            hi = max(a.strength, a.flat)
            n_lo, n_hi = min(int(a.steps * a.strength), a.steps), min(int(a.steps * hi), a.steps)
            extra = n_hi - n_lo          # the first steps of the run, which only the flat parts are free in
            kw = {}; flat_share = 0.0
            if extra > 0:
                g = torch.Generator().manual_seed(seed + 1)
                x0 = pipe.vae.encode(pipe.image_processor.preprocess(init).to(torch.float32)).latent_dist.sample(g) * pipe.vae.config.scaling_factor
                m = struct_mask(init, x0.shape[-2], x0.shape[-1]).to(x0.dtype)
                flat_share = float(1 - m.mean())
                nz = torch.randn(x0.shape, generator=g, dtype=x0.dtype)

                def pin(p, k, t, cb, x0=x0, m=m, nz=nz, extra=extra):
                    # Until the run reaches the noise level a plain --strength run would have started at, the drawn
                    # parts are held to the model render (noised to the current level) and only the flat parts
                    # develop. After that everything is denoised together, exactly as before.
                    if k < extra:
                        ts = p.scheduler.timesteps
                        j = int((ts == t).nonzero()[0]) + 1
                        held = p.scheduler.add_noise(x0, nz, ts[j:j + 1])
                        cb['latents'] = m * held + (1 - m) * cb['latents']
                    return cb
                kw = dict(callback_on_step_end=pin, callback_on_step_end_tensor_inputs=['latents'])
            img = pipe(prompt_embeds=pe, negative_prompt_embeds=ne, pooled_prompt_embeds=ppe, negative_pooled_prompt_embeds=npe, image=init,
                       strength=hi if extra > 0 else a.strength, num_inference_steps=a.steps, guidance_scale=a.guidance,
                       generator=torch.Generator().manual_seed(seed), **kw).images[0]
            t1 = time.time() - t
            img.save(os.path.join(ROOT, 'out', 'regen', i + '_1536.jpg'), quality=92)   # the diffusion output itself, before the 4x pass
            dt = finish(img, net, os.path.join(ROOT, 'out', 'regen', i + '.jpg'))
            idx.append({'id': i, 'model': 'SSD-1B (img2img from the 3D model render, seamless) + Real-ESRGAN x4', 'prompt': prompt(V[i]), 'seed': seed, 'strength': a.strength, 'steps': a.steps,
                        'flat_strength': hi if extra > 0 else a.strength, 'flat_share': round(flat_share, 3), 'dead_bands_filled': round(dead, 3)})
            json.dump(idx, open(os.path.join(ROOT, 'out', 'regen', f'index_{si}.json'), 'w'), ensure_ascii=False, indent=1)
            print('regen', i, f'diffusion {t1:.0f}s + upscale {dt:.0f}s', f'flat {flat_share:.0%} at {hi if extra > 0 else a.strength}', f'dead bands {dead:.0%} filled', flush=True)
        sheet('regen', ids)


if __name__ == '__main__':
    main()
