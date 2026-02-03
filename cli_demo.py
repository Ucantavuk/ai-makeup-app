
import argparse
import os
import sys
import cv2
import yaml
import zipfile
import uuid

# Add current directory to sys.path
sys.path.append(os.getcwd())

from FaceBoxes import FaceBoxes
from TDDFA import TDDFA
from utils.serialization import ser_to_obj_textured

def main(args):
    # Load config
    cfg = yaml.load(open(args.config), Loader=yaml.SafeLoader)

    # Init FaceBoxes and TDDFA
    # Use ONNX if available for speed
    onnx_flag = True
    if onnx_flag:
        import os
        os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
        os.environ['OMP_NUM_THREADS'] = '4'
        from FaceBoxes.FaceBoxes_ONNX import FaceBoxes_ONNX
        from TDDFA_ONNX import TDDFA_ONNX
        face_boxes = FaceBoxes_ONNX()
        tddfa = TDDFA_ONNX(**cfg)
    else:
        face_boxes = FaceBoxes()
        tddfa = TDDFA(gpu_mode=False, **cfg)

    # Read image
    img = cv2.imread(args.img)
    if img is None:
        print(f"Error: Could not read image {args.img}")
        return

    # Face detection
    boxes = face_boxes(img)
    print(f"Detected {len(boxes)} faces")

    if len(boxes) == 0:
        print("No faces detected.")
        return

    # Regress 3DMM params
    param_lst, roi_box_lst = tddfa(img, boxes)
    
    # Reconstruct vertices
    ver_lst = tddfa.recon_vers(param_lst, roi_box_lst, dense_flag=True)

    # Prepare output filenames
    if args.out:
        base_name = os.path.splitext(os.path.basename(args.out))[0]
        out_dir = os.path.dirname(args.out)
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir)
    else:
        base_name = f'results_{uuid.uuid4().hex}'
        out_dir = '.'
    
    obj_filename = os.path.join(out_dir, f'{base_name}.obj')
    
    # Export textured OBJ
    print(f"Exporting textured model to {obj_filename}...")
    ser_to_obj_textured(img, ver_lst, tddfa.tri, height=img.shape[0], wfp=obj_filename)
    
    # Zip the files
    zip_filename = os.path.join(out_dir, f'{base_name}.zip')
    print(f"Creating zip archive {zip_filename}...")
    
    with zipfile.ZipFile(zip_filename, 'w') as zipf:
        zipf.write(obj_filename, arcname=os.path.basename(obj_filename))
        
        mtl_file = os.path.join(out_dir, f'{base_name}.mtl')
        if os.path.exists(mtl_file):
            zipf.write(mtl_file, arcname=os.path.basename(mtl_file))
            
        tex_file = os.path.join(out_dir, f'{base_name}.jpg')
        if os.path.exists(tex_file):
            zipf.write(tex_file, arcname=os.path.basename(tex_file))
            
    print("Done!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='3DDFA_V2 CLI Demo')
    parser.add_argument('-c', '--config', type=str, default='configs/mb1_120x120.yml', help='path to config file')
    parser.add_argument('-i', '--img', type=str, required=True, help='path to image file')
    parser.add_argument('-o', '--out', type=str, help='output zip file path (optional)')
    
    args = parser.parse_args()
    main(args)
