import tensorflow as tf
from tensorflow.keras import layers, Model
import numpy as np
import matplotlib.pyplot as plt

# 配置参数
epochs = 50
latent_dim = 100

# 构建残差块
class ResidualBlock(layers.Layer):
    """
        Conv1(filters, 3x3, inputs) # 1.卷积层
    ->  BatchNormalization          # 2.批归一化
    ->  ReLU                        # 3.ReLU激活
    ->  Conv2(filters, 3x3)         # 4.卷积层
    ->  BatchNormalization          # 5.批归一化
    ->  add([inputs, x])            # 6.残差链接
    """

    def __init__(self, filters, kernel_size=3, strides=1):
        super().__init__()
        # 保存参数为实例变量（用于get_config）
        self.filters = filters
        self.kernel_size = kernel_size
        self.strides = strides

        self.conv1 = layers.Conv2D(filters, kernel_size, strides, padding='same')
        self.bn1 = layers.BatchNormalization()
        self.relu = layers.ReLU()
        self.conv2 = layers.Conv2D(filters, kernel_size, padding='same')
        self.bn2 = layers.BatchNormalization()
        self.add = layers.Add()

    def call(self, inputs):
        x = self.conv1(inputs)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        return self.add([inputs, x])

    # 添加get_config方法，用于模型保存和加载
    def get_config(self):
        config = super().get_config()
        config.update({
            "filters": self.filters,
            "kernel_size": self.kernel_size,
            "strides": self.strides,
        })
        return config

# 构建条件生成器
def build_generator(latent_dim=100):
    """这段代码定义了一个条件生成对抗网络（CGAN）的生成器模型 用于根据噪声向量和类别标签生成手写数字图像(如MNIST数据集)。"""
    # 输入：噪声向量 + 数字标签
    noise = layers.Input(shape=(latent_dim,))       # 噪声向量输入(默认100维)
    label = layers.Input(shape=(1,), dtype='int32') # 数字标签输入(0-9)

    # 标签嵌入并调整形状
    label_embed = layers.Embedding(10, 50)(label)   # 将整数标签映射为50维稠密向量
    label_embed = layers.Dense(7 * 7)(label_embed)                      # 将50维向量扩展到49维(7×7)
    label_embed = layers.Reshape((7, 7, 1))(label_embed)                # 转换为7×7空间分辨率单通道的特征图

    # 噪声处理
    noise_dense = layers.Dense(7 * 7 * 128)(noise)                      # 将100维噪声扩展为6272维(7×7×128)
    noise_reshape = layers.Reshape((7, 7, 128))(noise_dense)            # 转换为7×7空间分辨率128通道的特征图

    # 合并噪声和标签 noise_reshape形状(7, 7, 128) label_embed形状(7, 7, 1) 沿最后一个维度合并
    merged = layers.Concatenate()([noise_reshape, label_embed])         # 输出形状(7, 7, 129)

    # 第一次上采样 (7, 7, 129) -> (14, 14, 128)
    x = layers.Conv2DTranspose(128, 4, strides=2, padding='same')(merged)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # 添加残差块 (14, 14, 128) -> (14, 14, 128)
    x = ResidualBlock(128)(x)

    # 第二次上采样 (14, 14, 128) -> (28, 28, 64)
    x = layers.Conv2DTranspose(64, 4, strides=2, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # 最终输出 (28, 28, 64) -> (28, 28, 1)
    img = layers.Conv2D(1, 7, padding='same', activation='tanh')(x)

    return Model([noise, label], img, name='Generator')

def build_discriminator():
    """这段代码定义了一个条件生成对抗网络（CGAN）的判别器模型，用于判断输入的图像是真实图像还是生成器生成的假图像，同时考虑图像与标签的匹配关系。"""
    # 输入：图片 + 数字标签
    img = layers.Input(shape=(28, 28, 1))           # 图像输入(MNIST尺寸)
    label = layers.Input(shape=(1,), dtype='int32') # 数字标签输入(0-9)

    # 第一次下采样 (28, 28, 1) -> (14, 14, 64)
    x = layers.Conv2D(64, 3, strides=2, padding='same')(img)
    x = layers.LeakyReLU(0.2)(x)                    # 负斜率0.2的LeakyReLU
    x = layers.Dropout(0.3)(x)                      # 30%的dropout防止过拟合

    # 添加残差块 (14, 14, 64) -> (14, 14, 64)
    x = ResidualBlock(64)(x)

    # 第二次下采样 (14, 14, 64) -> (7, 7, 128)
    x = layers.Conv2D(128, 3, strides=2, padding='same')(x)
    x = layers.LeakyReLU(0.2)(x)                    # 负斜率0.2的LeakyReLU
    x = layers.Dropout(0.3)(x)                      # 30%的dropout防止过拟合

    # 标签处理
    label_embed = layers.Embedding(10, 50)(label)   # 将整数标签映射为50维稠密向量
    label_embed = layers.Dense(7 * 7 * 1)(label_embed)                  # 将50维向量扩展到49维(7×7)
    label_reshape = layers.Reshape((7, 7, 1))(label_embed)              # 转换为7×7空间分辨率单通道的特征图

    # 合并图片特征和标签 x形状(7, 7, 128) label_reshape形状(7, 7, 1) 沿最后一个维度合并
    merged = layers.Concatenate()([x, label_reshape])                   # 输出形状(7, 7, 129)

    # 分类层
    x = layers.Flatten()(merged)                                        # 7x7x129 -> 6321维向量
    x = layers.Dense(128)(x)                                            # 全连接层压缩特征
    x = layers.LeakyReLU(0.2)(x)                                        # 激活函数
    validity = layers.Dense(1, activation='sigmoid')(x)            # 真/假概率

    return Model([img, label], validity, name='Discriminator')

class ConditionalGAN(Model):
    def __init__(self, generator, discriminator, latent_dim):
        super().__init__()
        self.generator = generator          # 生成器模型
        self.discriminator = discriminator  # 判别器模型
        self.latent_dim = latent_dim        # 噪声向量维度
        self.gen_loss_tracker = tf.keras.metrics.Mean(name="gen_loss")      # 生成器损失跟踪器
        self.disc_loss_tracker = tf.keras.metrics.Mean(name="disc_loss")    # 判别器损失跟踪器

    @property
    def metrics(self):                      # 返回需要跟踪的指标列表
        return [self.gen_loss_tracker, self.disc_loss_tracker]

    def compile(self, g_optimizer, d_optimizer, loss_fn):
        super().compile()
        self.g_optimizer = g_optimizer      # 生成器优化器
        self.d_optimizer = d_optimizer      # 判别器优化器
        self.loss_fn = loss_fn              # 损失函数

    def train_step(self, data):
        # 正确解包数据：data是一个包含(images, labels)的元组
        real_images, real_labels = data         # 从输入数据中解包出真实图像和对应的标签
        batch_size = tf.shape(real_images)[0]   # 获取当前批次的尺寸大小

        random_latent_vectors = tf.random.normal(shape=(batch_size, self.latent_dim))   # 生成随机噪声        形状为(batch_size, latent_dim)
        generated_images = self.generator([random_latent_vectors, real_labels])         # 使用生成器生成假图片 输出形状为(batch_size, 28, 28, 1) input为(noise, label) 形状为((batch_size, latent_dim), (batch_size, 1))
        combined_images = tf.concat([generated_images, real_images], axis=0)            # 合并真实和生成的图片 输出形状为(batch_size*2, 28, 28, 1)
        combined_labels = tf.concat([real_labels, real_labels], axis=0)                 # 合并标签 输出形状为(batch_size*2, 1) 假图片使用真实标签因为我们要骗过判别器

        # 为判别器创建标签：假图片为0 真图片为1  形状为(batch_size*2, 1)
        disc_labels = tf.concat([tf.zeros((batch_size, 1)), tf.ones((batch_size, 1))], axis=0)
        # 添加随机噪声 范围[0, 0.05] 到标签 形状为(batch_size*2, 1)
        disc_labels += 0.05 * tf.random.uniform(tf.shape(disc_labels))

        # 训练判别器
        with tf.GradientTape() as tape:
            predictions = self.discriminator([combined_images, combined_labels])
            d_loss = self.loss_fn(disc_labels, predictions)
        grads = tape.gradient(d_loss, self.discriminator.trainable_weights)
        self.d_optimizer.apply_gradients(
            zip(grads, self.discriminator.trainable_weights)
        )

        # 训练生成器
        misleading_labels = tf.ones((batch_size, 1))  # 想让判别器认为生成的图片是真的

        with tf.GradientTape() as tape:
            generated_images = self.generator([random_latent_vectors, real_labels])
            predictions = self.discriminator([generated_images, real_labels])
            g_loss = self.loss_fn(misleading_labels, predictions)
        grads = tape.gradient(g_loss, self.generator.trainable_weights)
        self.g_optimizer.apply_gradients(zip(grads, self.generator.trainable_weights))

        # 更新指标
        self.gen_loss_tracker.update_state(g_loss)
        self.disc_loss_tracker.update_state(d_loss)

        return {
            "g_loss": self.gen_loss_tracker.result(),
            "d_loss": self.disc_loss_tracker.result(),
        }


# 5. 数据准备和训练
def prepare_data():
    # 加载MNIST数据集
    (x_train, y_train), (_, _) = tf.keras.datasets.mnist.load_data()

    # 数据预处理
    x_train = x_train.astype('float32') / 127.5 - 1.0  # 归一化到[-1, 1]
    x_train = np.expand_dims(x_train, axis=-1)  # 增加通道维度

    # 创建TensorFlow数据集
    dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    dataset = dataset.shuffle(buffer_size=1024).batch(128)

    return dataset


# 6. 训练模型
def train_gan():
    # 创建模型
    latent_dim = 100
    generator = build_generator(latent_dim)
    discriminator = build_discriminator()

    # 编译GAN
    gan = ConditionalGAN(generator, discriminator, latent_dim)
    gan.compile(
        g_optimizer=tf.keras.optimizers.Adam(0.0002, beta_1=0.5),
        d_optimizer=tf.keras.optimizers.Adam(0.0002, beta_1=0.5),
        loss_fn=tf.keras.losses.BinaryCrossentropy()
    )

    # 准备数据
    dataset = prepare_data()

    # 训练过程中保存最佳权重
    history = gan.fit(
        dataset,
        epochs=epochs,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                "cgan_mnist.keras",
                save_weights_only=True,
                save_best_only=True,
                monitor='d_loss',  # 改为监控判别器的训练损失
                mode='min'  # 损失越小越好（因为是监控d_loss）
            )
        ]
    )

    return gan, history, generator, discriminator


# 7. 生成数字图片
def generate_digits(generator, num_examples=10):
    # 生成10个数字（0-9各一个）
    noise = tf.random.normal([10, 100])
    labels = tf.constant([i for i in range(10)])
    generated = generator.predict([noise, labels])

    # 可视化结果
    plt.figure(figsize=(15, 2))
    for i in range(10):
        plt.subplot(1, 10, i + 1)
        plt.imshow(generated[i, :, :, 0] * 0.5 + 0.5, cmap='gray')  # 反归一化
        plt.axis('off')
        plt.title(str(i))
    plt.tight_layout()
    plt.savefig('generated_digits.png')
    plt.show()


# 主程序
if __name__ == "__main__":
    # 训练模型（获取生成器和判别器）
    gan, history, generator, discriminator = train_gan()

    # 分别保存生成器和判别器（包含结构和权重）
    generator.save('generator.keras')           # 保存生成器
    discriminator.save('discriminator.keras')   # 保存判别器

    # 生成示例图片
    generate_digits(gan.generator)

    # 绘制训练损失曲线
    plt.figure(figsize=(10, 5))
    plt.plot(history.history['g_loss'], label='Generator Loss')
    plt.plot(history.history['d_loss'], label='Discriminator Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training Loss')
    plt.savefig('training_loss.png')
    plt.show()