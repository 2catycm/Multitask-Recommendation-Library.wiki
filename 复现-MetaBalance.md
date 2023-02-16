## 论文与理论回顾
《MetaBalance: Improving Multi-Task Recommendations via Adapting Gradient Magnitudes of Auxiliary Tasks》论文提出了一种解决多任务学习不同任务优化方向冲突的方法，以提高多任务学习的泛化能力。与其他方法的不同点有
- 与关注于模型结构的MMOE，PLE等模型不同，MetaBalance关注于优化器（输入模型、模型参数、模型参数这一轮的梯度，对模型进行优化的函数）的设计而非网络结构。
- MetaBalance属于 “Auxiliary Learning”，即为了主任务获得高性能，允许牺牲辅助任务的性能。
- 以往的Auxiliary Learning关注于梯度的方向，如果发现梯度方向与主任务不一致，就减小辅助任务的梯度，MetaBalance直接关注梯度的大小。
- MetaBalance 之所以叫做“自动、动态调参”，是相对于“手动给每个任务附一个权重，然后（用网格搜索）调这个权重看看怎么样性能更好”这种方法而言的。
- 类似的多任务平衡论文，比如gradnorm， MGDA，Uncertainty等，有不同的Motivation和方法，也是调整梯度的大小，也是自动调参、动态调参（每一轮训练有不同的权重）。MetaBalance自称效果最好。

MetaBalance的公式很简单, 我们以例子来说明。假设有三个二分类任务，使用Shared Bottom结构来多任务学习地实现这两个任务。不妨设第0个任务是主任务，第1个和第2个任务是辅助任务。输入为x向量，输出为y向量，a向量为中间表示。b为bottom函数，t为tower函数。

$$a = b_{shared}(x, \theta)$$

$$y_0 = t_{0}(a, \theta_0) $$

$$y_1 = t_{1}(a, \theta_1) $$

$$y_2 = t_{2}(a, \theta_2) $$



要训练这个神经网络，给定数据集D = { $x_i, t_i$ },  $t_i$ 为三维向量，我们要计算Loss并反向传播。具体的Loss函数可以选择不同的，但是都是通过y和t的关系计算的。我们可以计算出 $L_0, L_1, L_2$ 。
这三个Loss是三个不同Tower出来的，用他们分别训练三个Tower的参数（ $\theta_0, \theta_1, \theta_2$ ）没有问题，也没有冲突。
问题的关键是 $\theta$ 如何训练。
反向传播到shared_bottom 层的时候，来自三个任务的Loss有三个更新梯度叠加，用来更新 $\theta$ ， 于是此时MetaBalance开始介入。

没有介入前，
$G = G_0+G_1+G_2$
G是上文L对 $\theta$ 的偏导数, 形状和 $\theta$ 一样，得到G之后 $\theta-=learning rate \times G$ 

介入后, 
$G = \sum_{i=0}^{2} G_i * \frac{|G_0|}{|G_i|}$

为了提高自适应能力，MetaBalance还加入超参数r，变成
$G = \sum_{i=0}^{2} (G_i * \frac{|G_0|}{|G_i|} * r + G_i * (1-r))$

## 目前已经实现的内容

### 区分共享参数和非共享参数
MetaBalance管理的是共享参数的训练问题，对于非共享参数并不做平衡。就是因为这一点，MetaBalance才比较独特。我们要实现MetaBalance，首先要分开多任务模型的两类参数。目前的实现方法如下：
1. 模型的代码放在`models`文件夹（python模块）下。`train.py`调用在`__init__.py`中的定义的`get_model`工厂方法获得一个模型。
2. `models`文件夹下的每一个模型类，都实现了我们在`abstract_multitask_model.py`定义的抽象类`MultitaskModel`，要求必须有这两个方法。
![image](https://user-images.githubusercontent.com/41530341/219307727-aa29bbd4-047b-4c40-bfb3-e63f145e00f1.png)
这两个方法与Pytorch的`torch.nn.Module.parameters`方法类似，返回模型的参数的生成器（列表），只是因为是多任务模型，做了区分。

### 训练器

不同模型的训练过程可能不同，比如MetaHeac模型要用“MetaTrain”的方法。我们把训练过程抽象为“训练器”，放在`trainers`文件夹下。MetaBalance的训练过程也与普通的训练不同，所以我们专门也写了一个训练器, BalanceTrainer。要在`train.py`获得这个训练器，我们调用工厂方法`trainers.get_trainer`, 传入do_balance参数为True。

下面我们来看BalanceTrainer的实现，关键的代码只有几行：
```python
self.model.zero_grad()  # 清空上一轮训练的梯度。
loss.backward(retain_graph=True) # loss是所有任务的loss的和。反向传播的时候，我们求出了 share层的 G_0+G_1+G_2。 也求出了specific层的 G_0, G_1, G_2
self.multitask_balancer.step(loss_list)  # loss_list是三个任务loss的列表。如果我们用MetaBalance算法，multitask_balancer就是MetaBalance的平衡器。平衡器表面上的效果是强行修改刚才loss.backward求出来的梯度，当然，只修改share层的 G_0, G_1, G_2。
self.optimizer_taskLayer.step() # 这个优化器构造的时候给了他model的specific参数，所以优化的时候只优化那些。
self.optimizer_sharedLayer.step() # 这个优化器构造的时候给了他model的share参数。
```

### 平衡器实际上在干什么
loss.backward的时候，share层的梯度只能求出三个Loss叠加的和，那这样的话平衡器怎么去修改这三个Loss呢？
看到`multi_balancer`文件夹下的MetaBalance类，这个是MetaBalance开源代码直接搬过来的。
1. 平衡器首先是（继承）Pytorch的优化器，所以平衡器要构造，需要给要被优化的模型参数。这里我们在`train.py`里面要把share层参数给他。
2. 平衡器针对多个任务的loss列表优化。操作是反向传播每一个loss，然后针对每一个共享参数建立一个大小的记录，按照公式修改.grad
3. 平衡器是完整版的MetaBalance，除了上面的公式，还加上了一个指数移动加权平均来估计梯度向量的大小。

![image](https://user-images.githubusercontent.com/41530341/219317907-e409e60f-7a55-4c78-adcf-6f2d1dd6e595.png)



## 需要实现的内容

1. 修改train.py, 以支持MetaBalance的训练。
2. 检查一下上面训练MetaBalance的逻辑对不对，或者能不能简化（可能只需要Balancer，不需要另外两个Optimizer就可以训练了，那就简化）。

train.py的大致结构如下：
- 从命令行读取训练配置文件（yaml）的路径，解析配置文件, 得到params变量。这个变量是字典（也是对象，可以用.的语法访问其中的内容），与yaml中的内容一一对应。
- 进入`main`函数。根据yaml文件的控制，做不同配置

 - 获得GPU设备
 - 加载数据集
 - 加载模型，迁移预训练的模型
 - 加载损失函数
 - 加载callback，比如earlystopper。
 - 加载优化器
 - 加载训练器
 - 开始训练，每一轮训练调用训练器。

要改的地方是“加载优化器”和“加载训练器”， 在110行附近。yaml文件中，如果要启动MetaBalance优化，params.do_balance参数为true。这个时候要获得MetaBalance的专属训练器，还要有两种参数的分别的优化器。


