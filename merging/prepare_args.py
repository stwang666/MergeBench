import argparse

def create_parser():
    _parser = argparse.ArgumentParser(description='Configuration for MergeBench')

    # DDP
    _parser.add_argument("--local_rank", type=int, default=0)

    # Task arithmetic
    _parser.add_argument('--scaling-coef', default=1, type=float)

    # TIES
    _parser.add_argument('--K', default=0.2, type=float)
    _parser.add_argument('--merge_func', default="sum", type=str)

    # DARE
    _parser.add_argument('--p', default=0.8, type=float)

    # LocalizeAndStitch
    _parser.add_argument('--sigmoid_bias', default=3, type=float)
    _parser.add_argument('--sparsity', default=0.1, type=float)
    _parser.add_argument('--lr', default=1e8, type=float)
    _parser.add_argument('--n_epochs', default=1, type=int)
    _parser.add_argument('--l1_strength', default=0.0, type=float)
    _parser.add_argument('--dataless', action='store_true')

    # Consensus
    _parser.add_argument('--k', default=2, type=int)
    _parser.add_argument('--lamda', default=0.5, type=float)

    # RegMean and RegMeanPlusPlus
    _parser.add_argument('--task_names', type=str)
    _parser.add_argument('--reduction', type=float)

    # Fisher
    _parser.add_argument("--fisher_only", action="store_true", help='fisher-stage1')
    _parser.add_argument("--merge_only", action="store_true", help='fisher-stage2')
    _parser.add_argument("--save_group", type=str, default=None)
    _parser.add_argument("--model_coeff_value", type=float, default=0.3)
    _parser.add_argument("--keep_checkpoints", action="store_true", help='whether delete intermediate files')

    # WUDI
    _parser.add_argument('--iter_num', default=300, type=int, help='WUDI optimization iterations')
    _parser.add_argument('--wudi_lr', default=2e-5, type=float, help='WUDI Adam learning rate')

    # WudiCMAES
    _parser.add_argument('--cma_iter_num', default=80, type=int, help='CMA-ES generations per layer')
    _parser.add_argument('--cma_popsize', default=16, type=int, help='CMA-ES population size')
    _parser.add_argument('--cma_sigma0', default=2.0, type=float, help='CMA-ES initial step size')
    _parser.add_argument('--omega_min', default=1e-4, type=float, help='Minimum omega value')
    _parser.add_argument('--omega_max', default=50, type=float, help='Maximum omega value')
    _parser.add_argument('--omega_prior_l2', default=1e-4, type=float, help='L2 regularization on log-omega')
    _parser.add_argument('--reg_eps', default=1e-8, type=float, help='Numerical stability epsilon')
    _parser.add_argument('--no_wandb', action='store_true', help='Disable WandB logging (enabled by default)')

    return _parser

def prepare_args(params):
    kwargs = {}
    if params.algo == 'TaskArithmetic':
        kwargs['scaling_coef'] = params.scaling_coef
    elif params.algo == 'TIES':
        kwargs['scaling_coef'] = params.scaling_coef
        kwargs['merge_func'] = params.merge_func
        kwargs['K'] = params.K
    elif params.algo == 'DARE':
        kwargs['scaling_coef'] = params.scaling_coef
        kwargs['p'] = params.p
    elif params.algo == 'LocalizeAndStitch':
        kwargs['sparsity'] = params.sparsity
        kwargs['dataless'] = params.dataless
        kwargs['sigmoid_bias'] = params.sigmoid_bias
        if not params.dataless:
            kwargs['learning_rate'] = params.lr
            kwargs['num_train_epochs'] = params.n_epochs
            kwargs['l1_strength'] = params.l1_strength
    elif params.algo == 'Consensus':
        kwargs['scaling_coef'] = params.scaling_coef
        kwargs['k'] = params.k
        kwargs['lamda'] = params.lamda
    elif params.algo == 'RegMean' or params.algo == 'RegMeanPlusPlus':
        kwargs['task_names'] = params.task_names
        kwargs['reduction'] = params.reduction
    elif params.algo == 'Fisher':
        kwargs['task_names'] = params.task_names
        kwargs['merge_only'] = params.merge_only
        kwargs['fisher_only'] = params.fisher_only
        kwargs['save_group'] = params.save_group
        kwargs['model_coeff_value'] = params.model_coeff_value
        kwargs['keep_checkpoints'] = params.keep_checkpoints
    elif params.algo == 'Wudi':
        kwargs['iter_num'] = params.iter_num
        kwargs['wudi_lr'] = params.wudi_lr
    elif params.algo == 'WudiCMAES':
        kwargs['iter_num'] = params.cma_iter_num
        kwargs['cma_popsize'] = params.cma_popsize
        kwargs['cma_sigma0'] = params.cma_sigma0
        kwargs['omega_min'] = params.omega_min
        kwargs['omega_max'] = params.omega_max
        kwargs['omega_prior_l2'] = params.omega_prior_l2
        kwargs['reg_eps'] = params.reg_eps
        kwargs['use_wandb'] = not params.no_wandb
    else:
        raise ValueError('No support merging method {}'.format(params.algo)) 

    return kwargs