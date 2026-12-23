"""Identity of the visible photo on Paint's white conditioning background.
Keep the canvas size; ignore container metadata and RGB beneath zero alpha.
Equality is grounds for abstention, NOT proof different images are independent."""
import hashlib,struct
from collections import Counter
from PIL import Image

def visible_id(path):
    with Image.open(path) as im:
        rgba=im.convert('RGBA');white=Image.new('RGB',rgba.size,'white')
        white.paste(rgba,mask=rgba.getchannel('A'))
        return hashlib.sha256(struct.pack('<II',*white.size)+white.tobytes()).digest()

def unique_sources(references,views):
    # Drop every member of an ambiguous group: do not choose its pose by order.
    ids={k:visible_id(references[k]) for k in views}
    counts=Counter(ids.values())
    return [k for k in views if counts[ids[k]]==1]

def require_distinct_photos(paths):
    ids=[visible_id(p) for p in paths]
    if len(set(ids))!=len(ids):raise ValueError('duplicate visible photo is not independent support')
