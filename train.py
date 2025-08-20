#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import torch
from random import randint
import uuid

import sys
from scene import Scene
from tqdm import tqdm

from argparse import ArgumentParser
from arguments import ModelParams
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

import torch.nn.functional as F
from PIL import Image

#/////////////////////////
import numpy as np
#////////////////////////

from encoders.XFeat.modules.xfeat import XFeat
from scene.sh_pointcloud import SHPointCloud, MLP

from utils.general_utils import image_process, sample_features, knn_feature_gather
from utils.loss_utils import  separation_loss_cosine_batch

"""
python train.py -s ../../GSplatLoc/gsplatloc-main/datasets/wholehead/ -m ../../GSplatLoc/gsplatloc-main/output_wholescene/img_2000_head 

we need to already train a 3DGS with xfeat feature in 15000 iteration and put it into the "output_wholescene/img_2000_head"
Training image must be put in datasets/wholehead/

If we train with disk, we need to point out in the dataset_reader.py where to find the pre-extract disk feature

"""



def training(dataset):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    scene = Scene(dataset, load_iteration=15000)
    
    mlp = MLP().to("cuda")
    shpc = SHPointCloud(mlp)
    shpc.init_sh_pc(dataset.source_path)
    
    xfeat = XFeat(top_k=4096)
    
    # 2D semantic feature map CNN decoder
    viewpoint_stack = scene.getTrainCameras().copy()
    num_iter = 15000
    
    iter_start = torch.cuda.Event(enable_timing = True)
    progress_bar = tqdm(range(0, num_iter), desc="Training progress")
    optimizer = torch.optim.Adam(list(shpc.parameters()), lr=1e-3)
    first_iter += 1
    
    for iteration in range(num_iter+1):

        iter_start.record()
        
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()

        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))
        try:
            image = Image.open(viewpoint_cam.image_path) 
        except:
            print(f"Error opening image: {viewpoint_cam.image_path}")
            continue
        
        original_image = image_process(image)

        gt_image = original_image.cuda()
        gt_feature_map = xfeat.get_descriptors(gt_image[None])[0]
        
        R =  viewpoint_cam.R
        t = viewpoint_cam.T       
        # 计算观察方向（点 - 相机中心）
        cam_center = -R.T @ t   # [3]
        
        pts_idx = viewpoint_cam.point3d_id
        pred_feat = shpc(pts_idx, cam_center)
        mask = pts_idx != -1
        
        feature_map = F.interpolate(gt_feature_map.unsqueeze(0), size=(gt_image.shape[1], gt_image.shape[2]), mode='bilinear', align_corners=True).squeeze(0) #640x480
        keypoint_feat = sample_features(torch.tensor(viewpoint_cam.keypoints[mask]).to("cuda"), feature_map)
        
        #For keypoints defined in each SFM image, get its closet neigbhour 16 keypoints and its relatives feature
        neighbor_feats, neighbor_dists = knn_feature_gather(pred_feat, torch.tensor(viewpoint_cam.keypoints[mask]).to("cuda"))
        neigbor_loss = separation_loss_cosine_batch(pred_feat, neighbor_feats, neighbor_dists)

                
        loss = 0.5*F.mse_loss(pred_feat,keypoint_feat) + 0.5*neigbor_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        with torch.no_grad():
            # Progress bar
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{loss.item():.{7}f}"})
                progress_bar.update(10)
            training_report(tb_writer, loss, iteration)
    progress_bar.close()
        

    print("\n[Data : {}] Saving", num_iter)

    #save feature point cloud 
    point_cloud_path = os.path.join(scene.model_path, "steerable_point_cloud/iteration_{}".format(15000))
    shpc.save_ply(os.path.join(point_cloud_path, "steerable_point_cloud.ply"))
    mlp = shpc.getMLP()
    torch.save(mlp.state_dict(), scene.model_path + "/steerable_mlp_" + str(iteration) + ".pth")


def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(tb_writer, loss, iteration):
     if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', loss.item(), iteration)
  

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)

    args = parser.parse_args(sys.argv[1:])

    
    print("Optimizing " + args.model_path)


    args.eval = True
    #####################
   
    training(lp.extract(args))

    # All done
    print("\nTraining complete.")
