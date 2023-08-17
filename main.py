'''Train CIFAR10/CIFAR100 with PyTorch.'''
import argparse
import random
import numpy as np
import os
from optimizers import (KFACOptimizer, KerKFACOptimizer, EKFACOptimizer)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import MultiStepLR

from tqdm import tqdm
from tensorboardX import SummaryWriter
from utils.network_utils import get_network
from utils.data_utils import get_dataloader, set_random_seed


# fetch args
parser = argparse.ArgumentParser()


parser.add_argument('--network', default='vgg16_bn', type=str)
parser.add_argument('--depth', default=32, type=int)
parser.add_argument('--dataset', default='cifar10', type=str)

# densenet
parser.add_argument('--growthRate', default=12, type=int)
parser.add_argument('--compressionRate', default=2, type=int)

# wrn, densenet
parser.add_argument('--widen_factor', default=1, type=int)
parser.add_argument('--dropRate', default=0.0, type=float)


parser.add_argument('--device', default='cuda', type=str)
parser.add_argument('--resume', '-r', action='store_true')
parser.add_argument('--load_path', default='', type=str)
parser.add_argument('--log_dir', default='runs/pretrain', type=str)


parser.add_argument('--seed', default=None, type=int)
parser.add_argument('--optimizer', default='kfac', type=str)
parser.add_argument('--batch_size', default=128, type=float)
parser.add_argument('--epoch', default=50, type=int)
parser.add_argument('--milestone', default='20,40', type=str)
parser.add_argument('--gamma', default=0.1, type=float)
parser.add_argument('--learning_rate', default=0.01, type=float)
parser.add_argument('--momentum', default=0.9, type=float)
parser.add_argument('--stat_decay', default=0.95, type=float)
parser.add_argument('--damping', default=0.03, type=float)
parser.add_argument('--kl_clip', default=1e-2, type=float)
parser.add_argument('--weight_decay', default=3e-3, type=float)
parser.add_argument('--kernel_fn', default='sob', type=str)
parser.add_argument('--use_qmc', default='True', type=bool)
parser.add_argument('--sob_s', default=1.0, type=float)
parser.add_argument('--temp', default=1., type=float)
parser.add_argument('--scale', default=1., type=float)
parser.add_argument('--TCov', default=10, type=int)
parser.add_argument('--TScal', default=10, type=int)
parser.add_argument('--TInv', default=100, type=int)
parser.add_argument('--extra', default=None, type=str)


parser.add_argument('--prefix', default=None, type=str)
args = parser.parse_args()

# set random seed
seed = set_random_seed(args.seed)

# init model
nc = {
    'cifar10': 10,
    'cifar100': 100,
    'fashion_mnist': 10
}
num_classes = nc[args.dataset]
net = get_network(args.network,
                  depth=args.depth,
                  num_classes=num_classes,
                  growthRate=args.growthRate,
                  compressionRate=args.compressionRate,
                  widen_factor=args.widen_factor,
                  dropRate=args.dropRate)
net = net.to(args.device)

# init dataloader
trainloader, testloader = get_dataloader(dataset=args.dataset,
                                         train_batch_size=args.batch_size,
                                         test_batch_size=256,
                                         scale=args.scale)

# init optimizer and lr scheduler
str_optimizer = args.optimizer
optim_name = args.optimizer.lower()
tag = optim_name
if optim_name == 'sgd':
    optimizer = optim.SGD(net.parameters(),
                          lr=args.learning_rate,
                          momentum=args.momentum,
                          weight_decay=args.weight_decay)
elif optim_name == 'kfac':
    optimizer = KFACOptimizer(net,
                              lr=args.learning_rate,
                              momentum=args.momentum,
                              stat_decay=args.stat_decay,
                              damping=args.damping,
                              kl_clip=args.kl_clip,
                              weight_decay=args.weight_decay,
                              TCov=args.TCov,
                              TInv=args.TInv)
elif optim_name == 'ker_kfac':
    str_optimizer += '_' + args.kernel_fn
    optimizer = KerKFACOptimizer(net,
                              lr=args.learning_rate,
                              momentum=args.momentum,
                              stat_decay=args.stat_decay,
                              damping=args.damping,
                              kl_clip=args.kl_clip,
                              weight_decay=args.weight_decay,
                              kernel_fn=args.kernel_fn,
                              sob_s=args.sob_s,
                              temp=args.temp,
                              helper_batch_size=512,
                              TCov=args.TCov,
                              TInv=args.TInv)
elif optim_name == 'ekfac':
    optimizer = EKFACOptimizer(net,
                               lr=args.learning_rate,
                               momentum=args.momentum,
                               stat_decay=args.stat_decay,
                               damping=args.damping,
                               kl_clip=args.kl_clip,
                               weight_decay=args.weight_decay,
                               TCov=args.TCov,
                               TScal=args.TScal,
                               TInv=args.TInv)
else:
    raise NotImplementedError

if args.milestone is None:
    lr_scheduler = MultiStepLR(optimizer, milestones=[int(args.epoch*0.4), int(args.epoch*0.8)], gamma=args.gamma)
else:
    milestone = [int(_) for _ in args.milestone.split(',')]
    lr_scheduler = MultiStepLR(optimizer, milestones=milestone, gamma=args.gamma)

# init criterion
criterion = nn.CrossEntropyLoss()

start_epoch = 0
best_acc = 0
if args.resume:
    print('==> Resuming from checkpoint..')
    assert os.path.isfile(args.load_path), 'Error: no checkpoint directory found!'
    checkpoint = torch.load(args.load_path)
    net.load_state_dict(checkpoint['net'])
    best_acc = checkpoint['acc']
    start_epoch = checkpoint['epoch']
    print('==> Loaded checkpoint at epoch: %d, acc: %.2f%%' % (start_epoch, best_acc))

# init summary writter

if args.extra is None:
    str_extra = ''
else:
    str_extra = '_' + args.extra
log_dir = os.path.join(
    args.log_dir, args.dataset, args.network, str_optimizer,
    # 'plot',
    # 'seed%d' % args.seed)
    'lr%.3f_wd%.4f_damping%.4f_kl%.4f_epoch%d_gamma%.2f_bs%d_scale%.1f_seed%d%s' %
    (args.learning_rate, args.weight_decay, args.damping, args.kl_clip,
     args.epoch, args.gamma, args.batch_size, args.scale, args.seed, str_extra))
if not os.path.isdir(log_dir):
    os.makedirs(log_dir)
writer = SummaryWriter(log_dir)
writer.add_hparams(vars(args), {'train/args': 0.})
# metrics = {'train/lr': None, 'train/loss': None, 'train/acc': None}

def train(epoch):
    print('\nEpoch: %d' % epoch)
    net.train()
    train_loss = 0
    correct = 0
    total = 0
    # load qmc samples for g_ij computation
    if args.use_qmc:

        # samples = np.load("samples_200.npy").astype(np.float32)
        # samples = samples.transpose()
        # samples = samples.reshape(samples.shape[0], 3, 32, 32)
        # samples = torch.from_numpy(samples).to(args.device)
        
         samples = [None] * 10
         for i in range(10):
            sample = np.load(f"samples_512_{i+1}.npy").astype(np.float32)
            sample = sample.transpose()
            sample = sample.reshape(sample.shape[0], 3, 32, 32)
            sample = torch.from_numpy(sample).to(args.device)
            samples[i] = sample

    lr_scheduler.step()
    desc = ('[%s][LR=%s] Loss: %.3f | Acc: %.3f%% (%d/%d)' %
            (tag, lr_scheduler.get_lr()[0], 0, 0, correct, total))

    writer.add_scalar('train/lr', lr_scheduler.get_lr()[0], epoch)

    prog_bar = tqdm(enumerate(trainloader), total=len(trainloader), 
                    desc=desc, leave=True)
    for batch_idx, (inputs, targets) in prog_bar:
        inputs, targets = inputs.to(args.device), targets.to(args.device)
        optimizer.zero_grad()
        sample_id = random.randint(0, 9)

        if hasattr(optimizer, '_kernel'):
            if args.use_qmc:
                kernel_inputs = samples[sample_id]
            else:
                kernel_inputs = inputs
            optimizer.update_kernel(kernel_inputs)

        outputs = net(inputs)
        loss = criterion(outputs, targets)
        if optim_name in ['kfac', 'ker_kfac', 'ekfac'] and \
            optimizer.steps % optimizer.TCov == 0:
            if args.use_qmc:
                fisher_outputs = net(samples[sample_id])
            else:
                fisher_outputs = outputs
            # compute true fisher
            optimizer.acc_stats = True
            with torch.no_grad():
                sampled_y = torch.multinomial(
                    torch.nn.functional.softmax(fisher_outputs.cpu().data, dim=1),
                    1).squeeze().cuda()
            loss_sample = criterion(fisher_outputs, sampled_y)
            loss_sample.backward(retain_graph=True)
            optimizer.acc_stats = False
            optimizer.zero_grad()  # clear the gradient for computing true-fisher.
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

        desc = ('[%s][LR=%s] Loss: %.3f | Acc: %.3f%% (%d/%d)' %
                (tag, lr_scheduler.get_lr()[0], train_loss / (batch_idx + 1), 100. * correct / total, correct, total))
        prog_bar.set_description(desc, refresh=True)

    writer.add_scalar('train/loss', train_loss/(batch_idx + 1), epoch)
    writer.add_scalar('train/acc', 100. * correct / total, epoch)


def test(epoch):
    global best_acc
    net.eval()
    test_loss = 0
    correct = 0
    total = 0
    desc = ('[%s][LR=%s] Loss: %.3f | Acc: %.3f%% (%d/%d)'
            % (tag,lr_scheduler.get_lr()[0], test_loss/(0+1), 0, correct, total))

    prog_bar = tqdm(enumerate(testloader), total=len(testloader), desc=desc, leave=True)
    with torch.no_grad():
        for batch_idx, (inputs, targets) in prog_bar:
            inputs, targets = inputs.to(args.device), targets.to(args.device)
            outputs = net(inputs)
            loss = criterion(outputs, targets)

            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            desc = ('[%s][LR=%s] Loss: %.3f | Acc: %.3f%% (%d/%d)'
                    % (tag, lr_scheduler.get_lr()[0], test_loss / (batch_idx + 1), 100. * correct / total, correct, total))
            prog_bar.set_description(desc, refresh=True)

    # Save checkpoint.
    acc = 100.*correct/total

    writer.add_scalar('test/loss', test_loss / (batch_idx + 1), epoch)
    writer.add_scalar('test/acc', 100. * correct / total, epoch)

    if acc > best_acc:
        print('Saving..')
        state = {
            'net': net.state_dict(),
            'acc': acc,
            'epoch': epoch,
            'loss': test_loss,
            'args': args
        }

        torch.save(state, '%s/%s_%s_%s%s_best.t7' % (log_dir,
                                                     args.optimizer,
                                                     args.dataset,
                                                     args.network,
                                                     args.depth))
        best_acc = acc


def main():
    for epoch in range(start_epoch, args.epoch):
        train(epoch)
        test(epoch)
    # writer.add_hparams(vars(args), metrics)
    writer.close()
    return best_acc


if __name__ == '__main__':
    main()


