import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

class PINN_module(nn.Module):
    def __init__(self, n_in, n_out, n_neu_x, n_neu_y, b, c_x, c_y, device, c_a=None, n_neu_a=1):
        super(PINN_module, self).__init__()
        self.regularizer = None
        self.n_in = n_in
        self.n_out = n_out
        self.n_neu_x = n_neu_x
        self.n_neu_y = n_neu_y
        self.n_neu_a = n_neu_a
        self.k_neighbors = int(1024)  # 降低邻居数，使其与小计算域匹配1024
        self.b = b
        self.device = device
        self.c, self.inputs_len = self.reviseC(c_x, c_y, c_a)

        self.net = LocalRBF(
            n_in=n_in, 
            n_out=n_out, 
            n_neu=self.inputs_len,
            centers=self.c,
            k_neighbors=self.k_neighbors,
            base_b=self.b
        )

    def reviseC(self, c_x, c_y, c_a=None):
        dx = (c_x[1] - c_x[0]) / (self.n_neu_x - 1)
        dy = (c_y[1] - c_y[0]) / (self.n_neu_y - 1)

        if self.n_in == 2:
            c = np.zeros((2, self.n_neu_x * self.n_neu_y), dtype='float32')
            k = 0
            for i in range(self.n_neu_x):
                for j in range(self.n_neu_y):
                    c[0, k] = i * dx + c_x[0]
                    c[1, k] = j * dy + c_y[0]
                    k = k + 1
        elif self.n_in == 3:
            if c_a is None:
                raise ValueError("c_a must be provided when n_in == 3")
            c = np.zeros((3, self.n_neu_x * self.n_neu_y * self.n_neu_a), dtype='float32')
            da = 0.0 if self.n_neu_a <= 1 else (c_a[1] - c_a[0]) / (self.n_neu_a - 1)
            k = 0
            for i in range(self.n_neu_x):
                for j in range(self.n_neu_y):
                    for m in range(self.n_neu_a):
                        c[0, k] = i * dx + c_x[0]
                        c[1, k] = j * dy + c_y[0]
                        c[2, k] = m * da + c_a[0]
                        k = k + 1
        else:
            raise ValueError(f"Unsupported n_in={self.n_in}. Only 2 or 3 are supported.")
        # distances = np.sqrt(c[0] ** 2 + c[1] ** 2)
        # indices_inside_circle = np.where(distances < R)[0]
        # c = np.delete(c, indices_inside_circle, axis=1)
        # plt.figure(figsize=(8, 6))
        # plt.scatter(c[0, :], c[1, :], c='blue', marker='o', s=1)
        # plt.colorbar(label='B')
        # plt.xlabel('X')
        # plt.ylabel('Y')
        # plt.title('111')
        # plt.show()
        length = c.shape[1]
        c = torch.tensor(c).to(self.device)
        return c, length

    def init_weights(self, layers):
        b = (np.ones((1, self.inputs_len)) * self.b).astype(np.float32)
        b = torch.from_numpy(b).to(self.device).requires_grad_(True)
        layers[0].b.data = b

    def forward(self, x):
         y = self.net(x)
         return y

class LocalRBF(nn.Module):
    def __init__(self, n_in, n_out, n_neu, centers, k_neighbors, base_b):
        super().__init__()
        self.n_in = n_in
        self.n_out = n_out
        self.n_neu = n_neu  # RBF中心点的总数
        self.k_neighbors = k_neighbors
        self.b = nn.Parameter(torch.ones(1, self.n_neu) * base_b)

        self.register_buffer('c', centers)
        self.output_weights = nn.Parameter(torch.randn(self.n_neu, self.n_out))
        nn.init.xavier_uniform_(self.output_weights)

        # Disable heavy CUDA timing by default to keep training throughput high.
        self.enable_timing = False
        
        # 计时统计变量
        self.forward_count = 0
        self.time_distance = 0.0
        self.time_topk = 0.0
        self.time_gather_activation = 0.0
        self.time_gather_weights = 0.0
        self.time_total = 0.0
        
        # 反向传播计时
        self.backward_count = 0
        self.time_backward = 0.0
        self.backward_start_event = None
        self.backward_end_event = None
        
        # Register backward hook only when timing is enabled.
        if self.enable_timing:
            self.register_full_backward_hook(self._backward_hook)

    def forward(self, inputs):
        # 创建CUDA事件用于精确计时
        if inputs.is_cuda and self.enable_timing:
            start_total = torch.cuda.Event(enable_timing=True)
            end_total = torch.cuda.Event(enable_timing=True)
            start_1 = torch.cuda.Event(enable_timing=True)
            end_1 = torch.cuda.Event(enable_timing=True)
            start_2 = torch.cuda.Event(enable_timing=True)
            end_2 = torch.cuda.Event(enable_timing=True)
            start_3 = torch.cuda.Event(enable_timing=True)
            end_3 = torch.cuda.Event(enable_timing=True)
            start_4 = torch.cuda.Event(enable_timing=True)
            end_4 = torch.cuda.Event(enable_timing=True)
            
            start_total.record()
            
            # T1: 距离矩阵计算
            start_1.record()
        
        t2 = torch.sum(inputs ** 2, dim=1, keepdim=True)
        D = torch.sum(self.c ** 2, dim=0, keepdim=True)
        t1 = (2 * torch.matmul(inputs, self.c))
        distances_squared = (t2 + D - t1)
        
        if inputs.is_cuda and self.enable_timing:
            end_1.record()
            
            # T2: KNN索引查找 (topk)
            start_2.record()

        # 2. 为每个输入点找到k个最近邻的索引
        _, indices = torch.topk(-distances_squared, k=self.k_neighbors, dim=1)  # [batch, k]

        if inputs.is_cuda and self.enable_timing:
            end_2.record()
            
            # T3: 激活值gather
            start_3.record()

        # 3. 只计算k个最近邻的激活值
        selected_distances = torch.gather(distances_squared, 1, indices)  # [batch, k]
        selected_b = torch.gather(self.b.expand(inputs.shape[0], -1), 1, indices)  # [batch, k]
        selected_activations = torch.exp(-selected_distances * selected_b**2)  # [batch, k]

        if inputs.is_cuda and self.enable_timing:
            end_3.record()
            
            # T4: 权重gather与聚合
            start_4.record()

        # 4. 提取k个最近邻对应的输出权重
        # output_weights 的形状是 [n_neu, n_out]
        # 需要将 indices 扩展以匹配维度
        expanded_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_out)  # [batch, k, n_out]
        batch_weights = self.output_weights.unsqueeze(0).expand(inputs.shape[0], -1, -1)  # [batch, n_neu, n_out]
        selected_weights = torch.gather(batch_weights, 1, expanded_indices)  # [batch, k, n_out]
        
        # 5. 局部聚合:将激活值与对应的权重相乘,然后求和
        # 这是解决顺序问题的核心步骤
        output = selected_activations.unsqueeze(-1) * selected_weights  # [batch, k, n_out]
        final_output = torch.sum(output, dim=1)  # 沿着k的维度求和 -> [batch, n_out]
        
        if inputs.is_cuda and self.enable_timing:
            end_4.record()
            end_total.record()
            
            # 同步并记录时间
            torch.cuda.synchronize()
            self.time_distance += start_1.elapsed_time(end_1)
            self.time_topk += start_2.elapsed_time(end_2)
            self.time_gather_activation += start_3.elapsed_time(end_3)
            self.time_gather_weights += start_4.elapsed_time(end_4)
            self.time_total += start_total.elapsed_time(end_total)
            self.forward_count += 1
            
            # 为反向传播准备计时事件
            self.backward_start_event = torch.cuda.Event(enable_timing=True)
            self.backward_end_event = torch.cuda.Event(enable_timing=True)
            self.backward_start_event.record()
        
        return final_output
    
    def _backward_hook(self, module, grad_input, grad_output):
        """反向传播hook，用于测量backward时间"""
        if self.backward_end_event is not None:
            self.backward_end_event.record()
            torch.cuda.synchronize()
            self.time_backward += self.backward_start_event.elapsed_time(self.backward_end_event)
            self.backward_count += 1
    
    def get_timing_stats(self):
        """返回平均耗时统计 (单位: ms)"""
        if self.forward_count == 0:
            return None
        return {
            'forward_count': self.forward_count,
            'backward_count': self.backward_count,
            'avg_distance_ms': self.time_distance / self.forward_count,
            'avg_topk_ms': self.time_topk / self.forward_count,
            'avg_gather_activation_ms': self.time_gather_activation / self.forward_count,
            'avg_gather_weights_ms': self.time_gather_weights / self.forward_count,
            'avg_total_forward_ms': self.time_total / self.forward_count,
            'avg_backward_ms': self.time_backward / self.backward_count if self.backward_count > 0 else 0.0,
            'total_distance_ms': self.time_distance,
            'total_topk_ms': self.time_topk,
            'total_gather_activation_ms': self.time_gather_activation,
            'total_gather_weights_ms': self.time_gather_weights,
            'total_forward_ms': self.time_total,
            'total_backward_ms': self.time_backward,
        }
    
    def reset_timing_stats(self):
        """重置计时统计"""
        self.forward_count = 0
        self.backward_count = 0
        self.time_distance = 0.0
        self.time_topk = 0.0
        self.time_gather_activation = 0.0
        self.time_gather_weights = 0.0
        self.time_total = 0.0
        self.time_backward = 0.0
