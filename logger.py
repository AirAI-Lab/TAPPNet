#!/usr/bin/python
# -*- encoding: utf-8 -*-

import os.path as osp
import time
import sys
import logging
import colorlog
from datetime import datetime

import torch
import torch.distributed as dist
import io

# 强制标准输出使用UTF-8编码（解决Windows终端问题）
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


def setup_logger(logpth):
    """配置CUDA风格日志系统

    Args:
        logpth (str): 日志文件保存目录
    """
    logfile = 'MySegNetV0_train_{}.log'.format(time.strftime('%Y-%m-%d-%H-%M-%S'))
    logfile = osp.join(logpth, logfile)

    # ==================== 日志格式配置 ====================
    # 控制台输出格式（带颜色和边框）
    CONSOLE_FORMAT = """%(log_color)s[%(levelname)s]%(message)s"""
    # 文件输出格式（简洁无颜色）
    FILE_FORMAT = '[%(asctime)s][%(levelname)s] %(filename)s:%(lineno)d - %(message)s'

    # ==================== 颜色配置 ====================
    COLOR_SCHEME = {
        'DEBUG': 'bold_purple',
        'INFO': 'bold_green',
        'WARNING': 'bold_yellow,bg_black',
        'ERROR': 'bold_red,bg_black',
        'CRITICAL': 'bold_white,bg_red',
    }

    # ==================== CUDA艺术字 ====================
    CUDA_BANNER = r"""
  ██████╗ ██╗   ██╗██████╗  █████╗
 ██╔════╝ ██║   ██║██╔══██╗██╔══██╗
 ██║  ███╗██║   ██║██║  ██║███████║
 ██║   ██║██║   ██║██║  ██║██╔══██║
 ╚██████╔╝╚██████╔╝██████╔╝██║  ██║
  ╚═════╝  ╚═════╝ ╚═════╝ ╚═╝  ╚═╝
    """

    # ==================== 初始化配置 ====================
    log_level = logging.INFO
    if dist.is_initialized() and not dist.get_rank() == 0:
        log_level = logging.ERROR

    # 控制台Handler（带颜色）
    console_handler = logging.StreamHandler()
    console_formatter = colorlog.ColoredFormatter(
        CONSOLE_FORMAT,
        log_colors=COLOR_SCHEME,
        datefmt='%H:%M:%S',
        reset=True
    )
    console_handler.setFormatter(console_formatter)

    # 文件Handler（UTF-8编码）
    file_handler = logging.FileHandler(logfile, encoding='utf-8')
    file_formatter = logging.Formatter(
        FILE_FORMAT,
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(file_formatter)

    # 清除现有Handler并重新配置
    logging.root.handlers = []
    logging.basicConfig(
        level=log_level,
        handlers=[console_handler, file_handler]
    )

    # ==================== 显示启动横幅 ====================
    if (not dist.is_initialized()) or (dist.get_rank() == 0):
        logger = logging.getLogger(__name__)

        # 显示CUDA LOGO
        logger.info(CUDA_BANNER)

        # 获取CUDA版本信息（如果可用）
        try:
            cuda_ver = torch.version.cuda or "Unknown"
        except:
            cuda_ver = "Unknown"

        # 显示初始化信息
        logger.info("▶ NVIDIA CUDA Accelerated (v%s) %s",
                    cuda_ver,
                    datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        logger.info("▶ Logging to: %s", osp.abspath(logfile))