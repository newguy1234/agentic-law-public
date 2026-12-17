"""Download the reader's original weights (about 64 GB of safetensors) into the Hugging Face cache.
Resumable; retries on network errors. Plain HTTP transfer (the Xet transfer stalled on this connection).

    python optimizer/lora/fetch_model.py
"""
import os
import time

os.environ.pop('HF_HUB_OFFLINE', None)
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '60')
from huggingface_hub import snapshot_download  # noqa: E402

for attempt in range(1, 500):
    try:
        path = snapshot_download('allenai/Olmo-3.1-32B-Instruct', max_workers=2,
                                 allow_patterns=['*.json', '*.safetensors', '*.jinja', '*.txt'])
        print('FETCH_DONE', path, flush=True)
        break
    except Exception as e:
        print(f'attempt {attempt} interrupted: {e!r}'[:300], flush=True)
        time.sleep(20)
else:
    print('FETCH_GAVE_UP', flush=True)
