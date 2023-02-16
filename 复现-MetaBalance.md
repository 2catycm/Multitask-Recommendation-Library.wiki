## 论文与理论回顾
《MetaBalance: Improving Multi-Task Recommendations via Adapting Gradient Magnitudes of Auxiliary Tasks》论文提出了一种解决多任务学习不同任务优化方向冲突的方法，以提高多任务学习的泛化能力。与其他方法的不同点有
- 与关注于模型结构的MMOE，PLE等模型不同，MetaBalance关注于优化器（输入模型、模型参数、模型参数这一轮的梯度，对模型进行优化的函数）的设计而非网络结构。
- MetaBalance属于 “Auxiliary Learning”，即为了主任务获得高性能，允许牺牲辅助任务的性能。
- 以往的Auxiliary Learning关注于梯度的方向，如果发现梯度方向与主任务不一致，就减小辅助任务的梯度，MetaBalance直接关注梯度的大小。
- MetaBalance 之所以叫做“自动、动态调参”，是相对于“手动给每个任务附一个权重，然后（用网格搜索）调这个权重看看怎么样性能更好”这种方法而言的。
- 类似的多任务平衡论文，比如gradnorm， MGDA，Uncertainty等，有不同的Motivation和方法，也是调整梯度的大小，也是自动调参、动态调参（每一轮训练有不同的权重）。MetaBalance自称效果最好。

MetaBalance的公式很简单, 我们以例子来说明。假设有三个二分类任务，使用Shared Bottom结构来多任务学习地实现这两个任务。不妨设第0个任务是主任务，第1个和第2个任务是辅助任务。输入为x向量，输出为y向量，a向量为中间表示。b为bottom函数，t为tower函数。

$$
a = b_{shared}(x, \theta)

y_0 = t_{0}(a, \theta_0) 

y_1 = t_{1}(a, \theta_1) 

y_2 = t_{2}(a, \theta_2) 

$$
要训练这个神经网络，给定数据集D = {$x_i, t_i$}, $t_i$为三维向量，我们要计算Loss并反向传播。具体的Loss函数可以选择不同的，但是都是通过y和t的关系计算的。我们可以计算出$L_0, L_1, L_2$。
这三个Loss是三个不同Tower出来的，用他们分别训练三个Tower的参数（$\theta_0, \theta_1, \theta_2$）没有问题，也没有冲突。
问题的关键是$\theta$ 如何训练。
反向传播到shared_bottom 层的时候，来自三个任务的Loss有三个更新梯度叠加，用来更新$\theta$， 于是此时MetaBalance开始介入。
没有介入前，
$G = G_0+G_1+G_2$
G是上文L对$\theta$的偏导数, 形状和$\theta$一样，得到G之后$\theta-=learning rate \cdots G$
介入后, 
$G = \sum_{i=0}^{2} G_i * \frac{|G_0|}{|G_i|}$
为了提高自适应能力，MetaBalance还加入超参数r，变成
$G = \sum_{i=0}^{2} (G_i * \frac{|G_0|}{|G_i|} * r + G_i * (1-r))$
