# Data Generation Orchestrator
#
# Connects parametric templates, view rendering, and op sequencing to
# produce the synthetic dataset.

import json
import logging
import os
import random
import time
from typing import Optional

from drawing2part.data_gen.templates import sample_random_part
from drawing2part.data_gen.op_vocabulary import encode_sequence, encode_op
from drawing2part.data_gen.view_renderer import render_views
from drawing2part.cad_kernel.step_export import export_part, shape_info

logging.basicConfig(level=logging.WARNING, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)
# Suppress noisy OCP/build123d context INFO logs
logging.getLogger('build123d').setLevel(logging.WARNING)
logging.getLogger('OCP').setLevel(logging.WARNING)


def generate_single_part(output_dir: str, part_id: str, rng: random.Random) -> bool:
    """Generate one random part, export STEP, render views, and save sequence."""
    
    parts_dir = os.path.join(output_dir, "parts")
    views_dir = os.path.join(output_dir, "views")
    seq_dir = os.path.join(output_dir, "sequences")
    
    os.makedirs(parts_dir, exist_ok=True)
    os.makedirs(views_dir, exist_ok=True)
    os.makedirs(seq_dir, exist_ok=True)
    
    try:
        template_name, part, ops = sample_random_part(rng)
        
        # 1. Geometry sanity check
        info = shape_info(part)
        if info["volume"] <= 0.0 or info["num_faces"] == 0:
            logger.warning(f"Part {part_id} ({template_name}) has invalid geometry (vol={info['volume']}). Skipping.")
            return False
            
        # 2. Export STEP
        step_path = os.path.join(parts_dir, f"{part_id}.step")
        export_part(part, step_path)
        
        # 3. Render Views
        view_paths = render_views(part, views_dir, part_id)
        
        # 4. Save Sequence (JSON)
        # We store both the readable ops and the encoded tokens
        tokens = encode_sequence(ops)
        
        seq_data = {
            "part_id": part_id,
            "template": template_name,
            "geometry": info,
            "ops": ops,
            "tokens": tokens,
            "views": {k: os.path.basename(v) for k, v in view_paths.items()}
        }
        
        seq_path = os.path.join(seq_dir, f"{part_id}.json")
        with open(seq_path, "w") as f:
            json.dump(seq_data, f, indent=2)
            
        return True
        
    except Exception as e:
        import traceback
        logger.error(f"Error generating part {part_id}: {e}")
        logger.error(traceback.format_exc())
        return False


def generate_dataset(output_dir: str, num_parts: int, seed: Optional[int] = None):
    """Generate a dataset of N parts."""
    rng = random.Random(seed)
    
    success_count = 0
    attempts = 0
    max_attempts = num_parts * 3
    
    start_time = time.time()
    
    logger.info(f"Starting generation of {num_parts} parts to {output_dir}")
    
    while success_count < num_parts and attempts < max_attempts:
        part_id = f"part_{success_count:06d}"
        attempts += 1
        
        if generate_single_part(output_dir, part_id, rng):
            success_count += 1
            if success_count % 10 == 0 or success_count == num_parts:
                logger.info(f"Progress: {success_count}/{num_parts} ({(success_count/num_parts)*100:.1f}%)")
                
    elapsed = time.time() - start_time
    logger.info(f"Finished generating {success_count} parts in {elapsed:.1f}s ({elapsed/max(1, success_count):.2f}s/part).")
    
    if success_count < num_parts:
        logger.warning(f"Failed to generate requested {num_parts} parts. Too many failures ({attempts} attempts).")
