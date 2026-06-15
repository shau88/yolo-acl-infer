import os
import threading
import numpy as np
import ctypes
import acl # 直接调用 AscendCL pyACL，已在 CANN 8.2.RC2 和 CANN 9.0.0 环境验证
import cv2
from typing import Tuple, Union, Sequence, List
import logging
 
# ACL 常量定义（根据官方示例）
ACL_MEM_MALLOC_HUGE_FIRST = 0
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2
 
# 进程内 ACL 引用计数，支持释放后重新初始化（acl.init -> acl.finalize -> acl.init）
_acl_om_ref_count = 0
_acl_om_lock = threading.Lock()
 
 
class YOLOOmDetector:
    def __init__(
        self,
        model_path: str,
        device_id: int = 0,
        input_size: Union[Sequence[int], Tuple[int, int], List[int], None] = None,
        conf_th: float = 0.25,
        nms_th: float = 0.45,
        task_id: str = None
    ):
        """
        初始化 YOLO OM 检测器
        
        Args:
            model_path: OM 模型文件路径
            device_id: 设备ID（默认0）
            input_size: 输入尺寸（可选，支持 list 或 tuple），实际尺寸会从模型描述中自动读取
                       如果提供，仅用于验证是否与模型实际尺寸匹配
            conf_th: 置信度阈值（默认0.25）
            nms_th: NMS阈值（默认0.45）
            task_id: 任务ID（可选，用于日志）
        """
        
        self.model_path = model_path
        self.device_id = device_id
        self.conf_threshold = conf_th
        self.nms_threshold = nms_th
        self.task_id = task_id
        
        # input_size 参数用于兼容接口，实际输入尺寸从模型描述中自动获取
        # 如果提供了 input_size，仅用于验证是否与模型实际尺寸匹配（可选）
        self._expected_input_size = input_size
 
        # 将在 _load_model 中确定
        self.nc = None          # number of classes
        self.input_shape = None # (H, W)
        self.output_shape = None  # 输出 shape，用于后续 reshape
        self.model_input_index = 0
        self.dynamic_batch_index = None
        self.max_batch_size = 1
        self.current_batch_size = 1
 
        # ACL 资源
        self.model_id = None
        self.model_desc = None
        self.input_dataset = None
        self.output_dataset = None
        self.input_data = []
        self.output_data = []
        
        # 记录初始化时的进程ID，用于检测spawn模式下的新进程
        self._init_pid = os.getpid()
 
        try:
            self._init_acl()
            self._load_model()
        except Exception:
            # _init_acl 成功但 _load_model 失败时，需回滚 ACL 资源
            self._rollback_acl_on_init_failure()
            raise
 
    def _init_acl(self):
        """
        初始化 ACL 和设备上下文
        使用进程内引用计数，支持释放后重新初始化（acl.finalize -> acl.init）
        参考 AscendCL pyACL 初始化/Finalize 流程，CANN 8.2.RC2 与 CANN 9.0.0 均适用。
        """
        global _acl_om_ref_count
        with _acl_om_lock:
            if _acl_om_ref_count == 0:
                ret = acl.init()
                if isinstance(ret, tuple):
                    _, ret = ret
                if ret != 0:
                    raise RuntimeError(f"acl.init failed, ret={ret}")
            _acl_om_ref_count += 1
 
        # 设置设备（在 spawn 模式下，每个子进程都需要独立设置设备）
        ret = acl.rt.set_device(self.device_id)
        if isinstance(ret, tuple):
            _, ret = ret
        if ret != 0:
            with _acl_om_lock:
                _acl_om_ref_count -= 1
                if _acl_om_ref_count == 0:
                    try:
                        acl.finalize()
                    except Exception:
                        pass
            raise RuntimeError(f"acl.rt.set_device failed, ret={ret}")
 
        # 创建设备上下文（在 spawn 模式下，每个子进程都需要独立创建上下文）
        self.context, ret = acl.rt.create_context(self.device_id)
        if isinstance(ret, tuple):
            self.context, ret = ret
        if ret != 0:
            with _acl_om_lock:
                _acl_om_ref_count -= 1
                if _acl_om_ref_count == 0:
                    try:
                        acl.finalize()
                    except Exception:
                        pass
            raise RuntimeError(f"acl.rt.create_context failed, ret={ret}")
 
    def _rollback_acl_on_init_failure(self):
        """_init_acl 成功但 _load_model 失败时的回滚，释放 ACL 资源"""
        self._release_context_and_device()
 
    def _load_model(self):
        # 获取logger（与 YOLOOnnxDetector 保持一致）
        try:
            from decoupled_algorithms.log import get_api_logger
            logger = get_api_logger()
        except ImportError:
            logger = logging.getLogger("decoupled_algorithms.model")
            if not logger.handlers:
                handler = logging.StreamHandler()
                handler.setFormatter(logging.Formatter('%(asctime)s - [%(levelname)s] - %(message)s', 
                                                       datefmt='%Y-%m-%d %H:%M:%S'))
                logger.addHandler(handler)
                logger.setLevel(logging.INFO)
        
        # 获取模型名称（从路径中提取）
        model_name = os.path.basename(self.model_path) if self.model_path else "unknown"
        task_prefix = f"[Task:{self.task_id}] " if self.task_id else ""
        
        # 使用logger，同时输出到控制台和日志文件
        logger.info(f"{task_prefix}[YOLOOmDetector PID:{os.getpid()}] 准备加载模型: {model_name} (device_id={self.device_id})...")
        
        self.model_id, ret = acl.mdl.load_from_file(self.model_path)
        if ret != 0 or self.model_id is None:
            raise RuntimeError(f"Load model {self.model_path} failed, ret={ret}")
 
        self.model_desc = acl.mdl.create_desc()
        ret = acl.mdl.get_desc(self.model_desc, self.model_id)
        if ret != 0:
            raise RuntimeError("Get model desc failed")
 
        # === 输入 ===
        # 创建aclmdlDataset类型的数据，描述模型推理的输入
        self.input_dataset = acl.mdl.create_dataset()
        # 获取模型输入的数量
        input_num = acl.mdl.get_num_inputs(self.model_desc)
        self.input_data = []
        # 循环为每个输入申请内存，并将每个输入添加到aclmdlDataset类型的数据中
        for i in range(input_num):
            buffer_size = acl.mdl.get_input_size_by_index(self.model_desc, i)
            # 申请输入内存（按照官方示例的方式）
            buffer, ret = acl.rt.malloc(buffer_size, ACL_MEM_MALLOC_HUGE_FIRST)
            # 处理返回值可能是tuple的情况
            if isinstance(buffer, tuple):
                buffer, ret = buffer
            if isinstance(ret, tuple):
                _, ret = ret
            if ret != 0 or buffer == 0:
                raise RuntimeError(f"Malloc input buffer {i} failed, ret={ret}")
            data = acl.create_data_buffer(buffer, buffer_size)
            _, ret = acl.mdl.add_dataset_buffer(self.input_dataset, data)
            # 处理返回值可能是tuple的情况
            if isinstance(ret, tuple):
                _, ret = ret
            if ret != 0:
                raise RuntimeError(f"Add input dataset buffer {i} failed, ret={ret}")
            self.input_data.append({"buffer": buffer, "size": buffer_size})

        # 动态 batch OM 会额外暴露 ascend_mbatch_shape_data 控制输入
        # （CANN 9.0.0 文档中对应 set_dynamic_batch_size），业务图像输入仍然只有 images 一个。
        input_names = []
        for i in range(input_num):
            try:
                input_name = acl.mdl.get_input_name_by_index(self.model_desc, i)
            except Exception:
                input_name = ""
            input_names.append(input_name)

        dynamic_tensor_name = "ascend_mbatch_shape_data"
        if dynamic_tensor_name in input_names:
            self.dynamic_batch_index = input_names.index(dynamic_tensor_name)
            self.model_input_index = 0 if self.dynamic_batch_index != 0 else 1
        else:
            self.dynamic_batch_index = None
            self.model_input_index = 0

        normal_input_count = input_num - (1 if self.dynamic_batch_index is not None else 0)
        if normal_input_count != 1:
            raise ValueError(f"Only single image input models are supported, got inputs={input_names}")
 
        # 提取 H, W（假设 NCHW）
        # get_input_dims 返回 (dict, ret_code)，其中 dict 包含维度信息
        try:
            result = acl.mdl.get_input_dims(self.model_desc, self.model_input_index)
            # 处理返回值：可能是 (dict, ret_code) 或直接是 dict
            if isinstance(result, tuple):
                dim_info, ret_code = result
                if ret_code != 0:
                    raise RuntimeError(f"get_input_dims failed with ret_code: {ret_code}")
            else:
                dim_info = result
            
            # 从字典中提取维度数组
            if isinstance(dim_info, dict):
                if 'dims' in dim_info:
                    dims_list = dim_info['dims']
                    if isinstance(dims_list, (list, tuple)):
                        dims = [int(d) for d in dims_list]
                    else:
                        raise ValueError(f"Unexpected dims type: {type(dims_list)}")
                else:
                    raise ValueError(f"dict does not contain 'dims' key. Keys: {dim_info.keys()}")
            else:
                raise ValueError(f"Unexpected dim_info type: {type(dim_info)}")
        except Exception as e:
            raise RuntimeError(f"Failed to get input dimensions: {e}")
        
        full_shape = tuple(dims)  # e.g., (1, 3, 640, 640)
        
        # 处理不同的输入维度格式
        if len(full_shape) == 4:
            # NCHW 格式: (N, C, H, W)
            self.input_shape = (full_shape[2], full_shape[3])  # (H, W)
        elif len(full_shape) == 3:
            # 可能是 CHW 格式: (C, H, W)
            self.input_shape = (full_shape[1], full_shape[2])  # (H, W)
        elif len(full_shape) == 2:
            # 可能是 HW 格式: (H, W)
            self.input_shape = (full_shape[0], full_shape[1])  # (H, W)
        else:
            raise ValueError(f"Unsupported input shape: {full_shape}, expected 2, 3, or 4 dimensions")

        if len(full_shape) >= 1 and full_shape[0] > 0:
            self.max_batch_size = full_shape[0]
        elif len(full_shape) == 4:
            channel_count = full_shape[1]
            one_batch_bytes = channel_count * self.input_shape[0] * self.input_shape[1] * np.dtype(np.float32).itemsize
            self.max_batch_size = max(1, self.input_data[self.model_input_index]["size"] // one_batch_bytes)
        
        # 如果提供了预期的输入尺寸，进行验证（可选）
        if self._expected_input_size is not None:
            # ⭐ 修复：统一转换为tuple进行比较，避免list和tuple类型不匹配导致的误判
            expected = tuple(self._expected_input_size) if isinstance(self._expected_input_size, (list, tuple)) else self._expected_input_size
            if self.input_shape != expected:
                logger.warning(
                    f"{task_prefix}Input size mismatch: model expects {self.input_shape}, "
                    f"but config provided {self._expected_input_size}. Using model's actual size {self.input_shape}."
                )
 
        # === 输出 ===
        # 创建aclmdlDataset类型的数据，描述模型推理的输出
        self.output_dataset = acl.mdl.create_dataset()
        # 获取模型输出的数量
        output_num = acl.mdl.get_num_outputs(self.model_desc)
        self.output_data = []
        # 循环为每个输出申请内存，并将每个输出添加到aclmdlDataset类型的数据中
        for i in range(output_num):
            buffer_size = acl.mdl.get_output_size_by_index(self.model_desc, i)
            # 申请输出内存（按照官方示例的方式）
            buffer, ret = acl.rt.malloc(buffer_size, ACL_MEM_MALLOC_HUGE_FIRST)
            # 处理返回值可能是tuple的情况
            if isinstance(buffer, tuple):
                buffer, ret = buffer
            if isinstance(ret, tuple):
                _, ret = ret
            if ret != 0 or buffer == 0:
                raise RuntimeError(f"Malloc output buffer {i} failed, ret={ret}")
            data = acl.create_data_buffer(buffer, buffer_size)
            _, ret = acl.mdl.add_dataset_buffer(self.output_dataset, data)
            # 处理返回值可能是tuple的情况
            if isinstance(ret, tuple):
                _, ret = ret
            if ret != 0:
                raise RuntimeError(f"Add output dataset buffer {i} failed, ret={ret}")
            self.output_data.append({"buffer": buffer, "size": buffer_size})
        
        # 只支持单输出模型用于后续处理
        if output_num != 1:
            raise ValueError("Only single output models are supported for this postprocess")
 
        # 推断类别数 nc
        # get_output_dims 返回 (dict, ret_code)，其中 dict 包含维度信息
        try:
            result = acl.mdl.get_output_dims(self.model_desc, 0)
            # 处理返回值：可能是 (dict, ret_code) 或直接是 dict
            if isinstance(result, tuple):
                dim_info, ret_code = result
                if ret_code != 0:
                    raise RuntimeError(f"get_output_dims failed with ret_code: {ret_code}")
            else:
                dim_info = result
            
            # 从字典中提取维度数组
            if isinstance(dim_info, dict):
                if 'dims' in dim_info:
                    dims_list = dim_info['dims']
                    if isinstance(dims_list, (list, tuple)):
                        out_dims = [int(d) for d in dims_list]
                    else:
                        raise ValueError(f"Unexpected dims type: {type(dims_list)}")
                else:
                    raise ValueError(f"dict does not contain 'dims' key. Keys: {dim_info.keys()}")
            else:
                raise ValueError(f"Unexpected dim_info type: {type(dim_info)}")
        except Exception as e:
            raise RuntimeError(f"Failed to get output dimensions: {e}")
        
        out_shape = tuple(out_dims)  # YOLOv8 固定输出格式: (1, 4+nc, 8400)
        if len(out_shape) == 3:
            # YOLOv8/11 输出格式固定为 (1, 4+nc, num_anchors)
            # out_shape[1] = 4+nc, out_shape[2] = num_anchors (如8400)
            C = out_shape[1]  # 直接使用第二个维度作为 4+nc
            self.nc = C - 4
            if self.nc <= 0:
                raise ValueError(f"Invalid output shape {out_shape}: calculated nc={self.nc} <= 0")
            # 记录输出形状信息用于调试
            logger.debug(f"{task_prefix}输出形状: {out_shape}, 4+nc={C}, 类别数={self.nc}")
        else:
            raise ValueError(f"Unexpected output shape: {out_shape}, expected (N, 4+nc, num_anchors)")
        
        # 缓存输出 shape 供后续使用
        self.output_shape = out_shape
        
        # 模型加载成功日志
        logger.info(f"{task_prefix}[YOLOOmDetector PID:{os.getpid()}] ✅ 模型加载成功: {model_name}, "
                   f"输入尺寸: {self.input_shape}, 输出形状: {out_shape}, 类别数: {self.nc}")
 
    def _preprocess(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, Tuple[float, Tuple[int, int]], Tuple[int, int]]:
        h, w = image_bgr.shape[:2]
        scale = min(self.input_shape[0] / h, self.input_shape[1] / w)
        nh, nw = int(h * scale), int(w * scale)
        
        resized = cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.input_shape[0], self.input_shape[1], 3), 114, dtype=np.uint8)
        top = (self.input_shape[0] - nh) // 2
        left = (self.input_shape[1] - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized
        
        input_tensor = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        input_tensor = input_tensor.astype(np.float32) / 255.0
        input_tensor = input_tensor.transpose(2, 0, 1)[None]  # HWC -> NCHW
        
        return input_tensor.astype(np.float32), (scale, (left, top)), (h, w)
 
    def _postprocess(self, outputs, preprocess_info: Tuple[float, Tuple[int, int]], 
                     orig_size: Tuple[int, int]) -> dict:
        scale, (pad_left, pad_top) = preprocess_info
        orig_h, orig_w = orig_size
        
        # 检查输出格式（与 ONNX 代码保持一致）
        if not outputs or len(outputs) == 0:
            return {"bboxes": [], "labels": [], "scores": []}
        
        output = outputs[0]
        if output.ndim == 3:
            # YOLOv8 固定输出格式: (1, 4+nc, 8400)
            # 转置输出矩阵 (1, 4+nc, 8400) -> (8400, 4+nc)
            predictions = output[0].transpose()
        elif output.ndim == 2:
            # 已经是 (8400, 4+nc) 格式
            predictions = output
        else:
            # 尝试直接使用
            predictions = output.reshape(-1, output.shape[-1])
        
        # 提取坐标和分数
        boxes = predictions[:, :4]
        scores = predictions[:, 4:]
        
        max_scores = np.max(scores, axis=1)
        class_ids = np.argmax(scores, axis=1)
        
        mask = max_scores >= self.conf_threshold
        boxes = boxes[mask]
        max_scores = max_scores[mask]
        class_ids = class_ids[mask]
        
        if boxes.shape[0] == 0:
            return {"bboxes": [], "labels": [], "scores": []}
        
        
        cx, cy, w, h = boxes.T
        # Step 1: xywh -> xyxy（在缩放+填充后的图像坐标系中）
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2
        
        # x1, y1, x2, y2 = boxes.T
        x1 = (x1 - pad_left) / scale
        y1 = (y1 - pad_top) / scale
        x2 = (x2 - pad_left) / scale
        y2 = (y2 - pad_top) / scale
        
        x1 = np.clip(x1, 0, orig_w)
        y1 = np.clip(y1, 0, orig_h)
        x2 = np.clip(x2, 0, orig_w)
        y2 = np.clip(y2, 0, orig_h)
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
        
        indices = cv2.dnn.NMSBoxes(
            boxes_xyxy.tolist(),
            max_scores.tolist(),
            self.conf_threshold,
            self.nms_threshold
        )
        if indices is None or len(indices) == 0:
            return {"bboxes": [], "labels": [], "scores": []}
        
        indices = np.array(indices).reshape(-1)
        return {
            "bboxes": boxes_xyxy[indices].tolist(),
            "labels": class_ids[indices].tolist(),
            "scores": max_scores[indices].tolist()
        }
 
    def infer(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        input_tensor, preprocess_info, orig_size = self._preprocess(image_bgr)
        outputs = self._acl_infer(input_tensor)
        result = self._postprocess(outputs, preprocess_info, orig_size)
        bboxes = np.array(result["bboxes"], dtype=np.int32)
        labels = np.array(result["labels"], dtype=np.int32)
        scores = np.array(result["scores"], dtype=np.float32)
        return bboxes, labels, scores
 
    def _acl_infer(self, input_array: np.ndarray):
        """
        单进程 / 单上下文场景下的最小 ACL 推理实现。
        按照华为官方 pyACL 示例流程：
          - 准备连续的 float32 NCHW 输入
          - bytes_to_ptr / numpy_to_ptr 获取指针
          - HostToDevice memcpy
          - acl.mdl.execute
          - DeviceToHost memcpy 解析输出
        """
        # 获取 logger（复用全局日志）
        try:
            from decoupled_algorithms.log import get_api_logger
            logger = get_api_logger()
        except ImportError:
            logger = logging.getLogger("decoupled_algorithms.model")
            if not logger.handlers:
                handler = logging.StreamHandler()
                handler.setFormatter(logging.Formatter('%(asctime)s - [%(levelname)s] - %(message)s',
                                                       datefmt='%Y-%m-%d %H:%M:%S'))
                logger.addHandler(handler)
                logger.setLevel(logging.DEBUG)
 
        task_prefix = f"[Task:{self.task_id}] " if self.task_id else ""
        logger.debug(f"{task_prefix}[DEBUG] _acl_infer 开始执行，PID: {os.getpid()}")
 
        # 确保当前线程绑定到正确的 Context（多线程场景必须显式设置）
        try:
            # 在一个进程内，多个线程共享 Context，需要通过 set_context 切换当前线程使用的 Context
            ret_ctx = acl.rt.set_context(self.context)
            if isinstance(ret_ctx, tuple):
                _, ret_ctx = ret_ctx
            if ret_ctx != 0:
                raise RuntimeError(f"acl.rt.set_context failed, ret={ret_ctx}")
        except Exception as e:
            logger.error(f"{task_prefix}[ERROR] 设置ACL上下文失败: {e}")
            raise
 
        # 确保输入数组是连续的且为 float32
        if not input_array.flags['C_CONTIGUOUS']:
            input_array = np.ascontiguousarray(input_array, dtype=np.float32)
        else:
            input_array = input_array.astype(np.float32)
 
        batch_size = int(input_array.shape[0]) if input_array.ndim >= 1 else 1
        if batch_size < 1:
            raise ValueError(f"Invalid input batch size: {batch_size}")
        if batch_size > self.max_batch_size:
            raise ValueError(f"Input batch size {batch_size} exceeds model max batch {self.max_batch_size}")
        self.current_batch_size = batch_size

        input_item = self.input_data[self.model_input_index]
        if input_array.nbytes > input_item["size"]:
            raise ValueError(f"Input size mismatch: buffer capacity {input_item['size']}, got {input_array.nbytes}")

        if self.dynamic_batch_index is not None:
            ret = acl.mdl.set_dynamic_batch_size(
                self.model_id,
                self.input_dataset,
                self.dynamic_batch_index,
                batch_size
            )
            if isinstance(ret, tuple):
                _, ret = ret
            if ret != 0:
                raise RuntimeError(f"set_dynamic_batch_size failed, batch_size={batch_size}, ret={ret}")
 
        logger.debug(
            f"{task_prefix}[DEBUG] 输入数组准备完成: shape={input_array.shape}, "
            f"dtype={input_array.dtype}, nbytes={input_array.nbytes}, "
            f"contiguous={input_array.flags['C_CONTIGUOUS']}"
        )
 
        # 准备模型推理的输入数据指针（优先使用 bytes_to_ptr / numpy_to_ptr）
        bytes_data = None  # 保持引用，防止被垃圾回收
        if "bytes_to_ptr" in dir(acl.util):
            bytes_data = input_array.tobytes()
            np_ptr = acl.util.bytes_to_ptr(bytes_data)
            if isinstance(np_ptr, tuple):
                np_ptr, ret_code = np_ptr
                if ret_code != 0:
                    raise RuntimeError(f"bytes_to_ptr failed with ret_code: {ret_code}")
        elif "numpy_to_ptr" in dir(acl.util):
            np_ptr = acl.util.numpy_to_ptr(input_array)
            if isinstance(np_ptr, tuple):
                np_ptr, ret_code = np_ptr
                if ret_code != 0:
                    raise RuntimeError(f"numpy_to_ptr failed with ret_code: {ret_code}")
        else:
            # 备用方案：使用 ctypes
            np_ptr = input_array.ctypes.data_as(ctypes.c_void_p)
            if hasattr(np_ptr, "value"):
                np_ptr = np_ptr.value
 
        # 验证指针和目标缓冲区有效性
        if np_ptr is None or np_ptr == 0:
            raise RuntimeError("Failed to get valid pointer for input data")
        if input_item["buffer"] is None or input_item["buffer"] == 0:
            raise RuntimeError("Invalid device buffer for input data")
 
        logger.debug(
            f"{task_prefix}[DEBUG] 指针验证完成: np_ptr={np_ptr}, "
            f"device_buffer={input_item['buffer']}, "
            f"copy_size={input_array.nbytes}, buffer_size={input_item['size']}"
        )
 
        # Host → Device 拷贝
        logger.debug(f"{task_prefix}[DEBUG] 开始 HostToDevice memcpy")
        ret = acl.rt.memcpy(
            input_item["buffer"],
            input_item["size"],
            np_ptr,
            input_array.nbytes,
            ACL_MEMCPY_HOST_TO_DEVICE,
        )
        if isinstance(ret, tuple):
            _, ret = ret
        if ret != 0:
            error_msg = f"HostToDevice memcpy failed: {ret} (error code: {ret})"
            error_msg += f"\n  Device buffer: {input_item['buffer']}"
            error_msg += f"\n  Buffer size: {input_item['size']}"
            error_msg += f"\n  Host pointer: {np_ptr}"
            error_msg += f"\n  Input array shape: {input_array.shape}, dtype: {input_array.dtype}"
            error_msg += f"\n  Input array nbytes: {input_array.nbytes}"
            error_msg += f"\n  Input array is contiguous: {input_array.flags['C_CONTIGUOUS']}"
            logger.error(f"{task_prefix}[ERROR] {error_msg}")
            raise RuntimeError(error_msg)
        logger.debug(f"{task_prefix}[DEBUG] HostToDevice memcpy 成功")
 
        # 执行模型推理
        logger.debug(
            f"{task_prefix}[DEBUG] 开始执行模型推理: "
            f"model_id={self.model_id}, device_id={self.device_id}"
        )
        logger.debug(
            f"{task_prefix}[DEBUG] input_dataset: {self.input_dataset}, "
            f"output_dataset: {self.output_dataset}"
        )
        logger.debug(
            f"{task_prefix}[DEBUG] input_data[{self.model_input_index}]: buffer={input_item['buffer']}, "
            f"size={input_item['size']}, copy_size={input_array.nbytes}"
        )
        logger.debug(
            f"{task_prefix}[DEBUG] output_data[0]: buffer={self.output_data[0]['buffer']}, "
            f"size={self.output_data[0]['size']}"
        )
 
        ret = acl.mdl.execute(self.model_id, self.input_dataset, self.output_dataset)
        if isinstance(ret, tuple):
            _, ret = ret
        if ret != 0:
            error_msg = f"Model execute failed: {ret} (error code: {ret})"
            error_msg += f"\n  Model ID: {self.model_id}"
            error_msg += f"\n  Device ID: {self.device_id}"
            error_msg += f"\n  Context: {getattr(self, 'context', None)}"
            error_msg += f"\n  Input dataset: {self.input_dataset}"
            error_msg += f"\n  Output dataset: {self.output_dataset}"
            error_msg += f"\n  Input buffer: {input_item['buffer']}, size: {input_item['size']}"
            error_msg += f"\n  Output buffer: {self.output_data[0]['buffer']}, size: {self.output_data[0]['size']}"
            logger.error(f"{task_prefix}[ERROR] {error_msg}")
            raise RuntimeError(error_msg)
        logger.debug(f"{task_prefix}[DEBUG] 模型推理执行成功")
 
        # 处理模型推理的输出数据（保留原有实现）
        logger.debug(f"{task_prefix}[DEBUG] 开始处理输出数据，输出数量: {len(self.output_data)}")
        inference_result = []
        for i, item in enumerate(self.output_data):
            logger.debug(f"{task_prefix}[DEBUG] 处理输出 {i}: size={self.output_data[i]['size']}")
            buffer_host, ret = acl.rt.malloc_host(self.output_data[i]["size"])
            if isinstance(ret, tuple): 
                buffer_host, ret = ret
            if ret != 0 or buffer_host is None:
                error_msg = f"malloc_host failed for output {i}, ret={ret}, buffer_host={buffer_host}"
                logger.error(f"{task_prefix}[ERROR] {error_msg}")
                raise RuntimeError(error_msg)
            logger.debug(f"{task_prefix}[DEBUG] malloc_host 成功: buffer_host={buffer_host}")
            
            try:
                # 将推理输出数据从Device传输到Host
                # 根据官方示例，直接使用 self.output_data[i]["buffer"] 作为源地址
                logger.debug(f"{task_prefix}[DEBUG] 开始 DeviceToHost memcpy for output {i}")
                ret = acl.rt.memcpy(
                    buffer_host,
                    self.output_data[i]["size"],
                    self.output_data[i]["buffer"],
                    self.output_data[i]["size"],
                    ACL_MEMCPY_DEVICE_TO_HOST
                )
                if isinstance(ret, tuple): 
                    _, ret = ret
                if ret != 0:
                    error_msg = f"DeviceToHost memcpy failed for output {i}, ret={ret}"
                    logger.error(f"{task_prefix}[ERROR] {error_msg}")
                    raise RuntimeError(error_msg)
                logger.debug(f"{task_prefix}[DEBUG] DeviceToHost memcpy 成功 for output {i}")
                
                # 使用官方示例的方式转换数据
                if "ptr_to_bytes" in dir(acl.util):
                    bytes_out = acl.util.ptr_to_bytes(buffer_host, self.output_data[i]["size"])
                    data = np.frombuffer(bytes_out, dtype=np.float32)
                else:
                    # 备用方案：使用 ctypes
                    c_arr = (ctypes.c_float * (self.output_data[i]["size"] // 4)).from_address(buffer_host)
                    data = np.frombuffer(c_arr, dtype=np.float32)
                
                # 使用缓存的输出 shape 进行 reshape
                if i == 0:  # 只处理第一个输出（YOLO通常只有一个输出）
                    out_shape = self.output_shape
                    logger.debug(f"{task_prefix}[DEBUG] Reshape输出数据: shape={out_shape}, data_size={len(data)}")
                    data = data[:np.prod(out_shape)].reshape(out_shape)
                    if data.ndim == 3 and data.shape[0] >= self.current_batch_size:
                        data = data[:self.current_batch_size]
                    logger.debug(f"{task_prefix}[DEBUG] Reshape完成: data_shape={data.shape}")
                    inference_result.append(data)
                else:
                    inference_result.append(data)
            finally:
                acl.rt.free_host(buffer_host)
        
        logger.debug(f"{task_prefix}[DEBUG] _acl_infer 执行完成，返回结果数量: {len(inference_result)}")
        return inference_result
 
    def release(self):
        """
        显式释放 ACL 资源（供超时回收等场景调用）
        
        按照华为官方文档顺序释放：
        1. 释放模型推理的输入/输出内存和数据集
        2. 卸载模型、销毁模型描述
        3. 销毁 Context、重置 Device（避免资源泄漏导致后续 acl.init 失败）
        
        参考 AscendCL pyACL 模型资源释放、Context 销毁和 Finalize 流程。
        """
        if getattr(self, '_released', False):
            return
        try:
            self._release_model_resources()
            self._release_context_and_device()
        except Exception:
            pass
        finally:
            self._released = True
 
    def _release_model_resources(self):
        """释放模型、输入输出数据集及内存（按华为文档顺序）"""
        # 1. 释放输入资源：acl.rt.free -> acl.destroy_data_buffer -> acl.mdl.destroy_dataset
        if hasattr(self, 'input_data') and self.input_data:
            while self.input_data:
                item = self.input_data.pop()
                if item.get("buffer"):
                    try:
                        acl.rt.free(item["buffer"])
                    except Exception:
                        pass
 
        if hasattr(self, 'input_dataset') and self.input_dataset:
            try:
                input_number = acl.mdl.get_dataset_num_buffers(self.input_dataset)
                if isinstance(input_number, tuple):
                    input_number = input_number[0] if len(input_number) > 0 else 0
                for i in range(input_number):
                    data_buf = acl.mdl.get_dataset_buffer(self.input_dataset, i)
                    if data_buf:
                        acl.destroy_data_buffer(data_buf)
                acl.mdl.destroy_dataset(self.input_dataset)
            except Exception:
                pass
            self.input_dataset = None
 
        # 2. 释放输出资源
        if hasattr(self, 'output_data') and self.output_data:
            while self.output_data:
                item = self.output_data.pop()
                if item.get("buffer"):
                    try:
                        acl.rt.free(item["buffer"])
                    except Exception:
                        pass
 
        if hasattr(self, 'output_dataset') and self.output_dataset:
            try:
                output_number = acl.mdl.get_dataset_num_buffers(self.output_dataset)
                if isinstance(output_number, tuple):
                    output_number = output_number[0] if len(output_number) > 0 else 0
                for i in range(output_number):
                    data_buf = acl.mdl.get_dataset_buffer(self.output_dataset, i)
                    if data_buf:
                        acl.destroy_data_buffer(data_buf)
                acl.mdl.destroy_dataset(self.output_dataset)
            except Exception:
                pass
            self.output_dataset = None
 
        # 3. 卸载模型并销毁描述（按华为文档：先 unload 再 destroy_desc）
        if hasattr(self, 'model_id') and self.model_id is not None:
            try:
                acl.mdl.unload(self.model_id)
            except Exception:
                pass
            self.model_id = None
        if hasattr(self, 'model_desc') and self.model_desc:
            try:
                acl.mdl.destroy_desc(self.model_desc)
            except Exception:
                pass
            self.model_desc = None
 
    def _release_context_and_device(self):
        """
        销毁 Context、重置 Device，并在最后一个 OM 检测器释放时调用 acl.finalize()
        以便同一进程内支持释放后重新初始化（acl.init -> ... -> acl.finalize -> acl.init）
        参考 AscendCL pyACL Context 销毁、reset_device 和 Finalize 流程。
        注意：同一进程内多个 OM 模型（如 person + garbage）共享 ref_count。
        - reset_device 仅在最后一个检测器释放时调用，避免影响同设备上的其他模型。
        """
        global _acl_om_ref_count
        if hasattr(self, 'context') and self.context is not None:
            try:
                ret = acl.rt.destroy_context(self.context)
                if isinstance(ret, tuple):
                    _, ret = ret
            except Exception:
                pass
            self.context = None
        with _acl_om_lock:
            _acl_om_ref_count -= 1
            is_last = (_acl_om_ref_count == 0)
        # 仅当最后一个 OM 检测器释放时 reset_device 和 finalize，避免影响同进程内其他模型
        if is_last:
            if hasattr(self, 'device_id'):
                try:
                    ret = acl.rt.reset_device(self.device_id)
                    if isinstance(ret, tuple):
                        _, ret = ret
                except Exception:
                    pass
            try:
                acl.finalize()
            except Exception:
                pass
 
    def __del__(self):
        """
        析构函数：自动清理华为昇腾 ACL 资源
        
        在对象被垃圾回收时自动释放模型、数据集、内存缓冲区、Context、Device 等 ACL 资源。
        若已调用 release() 则跳过，避免重复释放。
        """
        try:
            if getattr(self, '_released', False):
                return
            self._release_model_resources()
            self._release_context_and_device()
        except Exception:
            pass
        finally:
            self._released = True
 
 
if __name__ == '__main__':
    import cv2
 
    model_path = "/workspace/pedestrian_vehicle_recog_system/weights/detect/yolo26x_best_dynamic_bs.om"
    image_path = "/workspace/yolo_infer_runtime/tests/2776349049_83bedde23c_z.jpg"
 
    model = YOLOOmDetector(model_path=model_path, conf_th=0.5, nms_th=0.5)
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
 
    bboxes, labels, scores = model.infer(img)
 
    for box, cls, score in zip(bboxes, labels, scores):
        xmin, ymin, xmax, ymax = box[:4]
        cv2.rectangle(img, (int(xmin), int(ymin)), (int(xmax), int(ymax)), (0, 0, 255), 2)
 
    cv2.imwrite("1.jpg", img)
    print(f"检测到 {len(bboxes)} 个目标")
