import torch
import time
from tqdm import tqdm
from merging_methods.merger import Merger


def get_merge_vector(vectors, iter_num=300, lr=2e-5):
    """
    WUDI-Merging core optimization algorithm.
    Minimizes interference between task vectors by optimizing a merged task vector
    using gradient descent on the interference loss.

    Reference: "Whoever Started the Interference Should End It" (ICML 2025)
    Algorithm 1 in the paper.

    :param vectors: Tensor of shape [num_models, *param_shape], stacked task vectors
    :param iter_num: int, number of optimization iterations (default 300)
    :param lr: float, learning rate for Adam optimizer (default 2e-5)
    :return: Tensor, the optimized merged task vector
    """
    # For 1D parameters (bias, layernorm), skip optimization and just sum
    if len(vectors.shape) <= 2:
        return torch.sum(vectors, dim=0)

    vectors = vectors.float().cuda()
    num_models = vectors.shape[0]

    # Initialize merged vector as sum of all task vectors
    merging_vector = torch.nn.Parameter(torch.sum(vectors, dim=0))
    optimizer = torch.optim.Adam([merging_vector], lr=lr)

    # Pre-compute L2 norms squared for loss normalization
    l2_norms = torch.square(torch.norm(vectors.reshape(num_models, -1), p=2, dim=1))

    for _ in range(iter_num):
        # Compute interference: (merged - task_i) @ task_i^T for each task i
        inner_product = torch.matmul(
            merging_vector.unsqueeze(0) - vectors,
            vectors.transpose(1, 2)
        )
        # Loss: sum of squared interference normalized by task vector magnitude
        loss = torch.sum(
            torch.square(inner_product) / l2_norms.unsqueeze(-1).unsqueeze(-1)
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return merging_vector.data.detach().cpu()


class Wudi(Merger):
    def __init__(self, base_model, ft_models, save_path):
        super().__init__(base_model, ft_models, save_path)

    def merge(self, **kwargs):
        iter_num = kwargs.get('iter_num', 300)
        lr = kwargs.get('wudi_lr', 2e-5)

        start = time.time()

        base_params = dict(self.base_model.named_parameters())

        # Compute per-parameter task vectors for all finetuned models
        param_task_vectors = {}
        for name in base_params:
            if 'embed' in name.lower() or 'lm_head' in name:
                continue
            vectors = []
            for ft_model in self.ft_ckpts:
                ft_params = dict(ft_model.named_parameters())
                tv = ft_params[name].data.cpu() - base_params[name].data.cpu()
                vectors.append(tv)
            param_task_vectors[name] = torch.stack(vectors)

        # Free finetuned model memory
        del self.ft_ckpts
        torch.cuda.empty_cache()

        # Apply WUDI optimization per parameter
        merged_state_dict = self.base_model.state_dict()
        for name, stacked_tvs in tqdm(param_task_vectors.items(), desc="WUDI merging"):
            merged_tv = get_merge_vector(stacked_tvs, iter_num=iter_num, lr=lr)
            merged_state_dict[name] = merged_state_dict[name].cpu() + merged_tv.to(merged_state_dict[name].dtype)

        self.base_model.load_state_dict(merged_state_dict)

        print(f"WUDI merging completed in {time.time() - start:.1f}s")

        self.base_model.save_pretrained(self.save_path)
        self.tokenizer.save_pretrained(self.save_path)
