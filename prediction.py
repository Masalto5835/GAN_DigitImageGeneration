import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras import layers

# 定义残差块类（加载模型时需要）
class ResidualBlock(layers.Layer):
    # 添加**kwargs接收所有额外参数（如name、trainable等）
    def __init__(self, filters, kernel_size=3, strides=1, **kwargs):
        # 将所有额外参数传递给父类
        super().__init__(**kwargs)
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

    def get_config(self):
        config = super().get_config()
        config.update({
            "filters": self.filters,
            "kernel_size": self.kernel_size,
            "strides": self.strides,
        })
        return config

def load_generator(model_path='generator.keras'):
    """加载保存的生成器模型"""
    # 加载模型时需要指定自定义层
    custom_objects = {'ResidualBlock': ResidualBlock}
    generator = tf.keras.models.load_model(model_path, custom_objects=custom_objects)
    return generator

def generate_digits_from_input(generator, digits, num_samples=1):
    """
    根据输入的数字列表生成对应图片
    参数:
        generator: 加载的生成器模型
        digits: 要生成的数字列表
        num_samples: 每个数字生成的样本数量（固定为1）
    """
    latent_dim = 100  # 与训练时保持一致
    num_digits = len(digits)
    total_samples = num_digits * num_samples

    # 生成噪声和对应的标签
    noise = tf.random.normal([total_samples, latent_dim])
    labels = tf.constant([digit for digit in digits for _ in range(num_samples)])

    # 生成图片
    generated_images = generator.predict([noise, labels])

    # 可视化结果（1行显示所有数字）
    plt.figure(figsize=(num_digits * 2, 2))  # 宽度根据数字数量调整，高度固定
    for i in range(total_samples):
        plt.subplot(num_samples, num_digits, i + 1)
        # 反归一化：从[-1, 1]转换到[0, 1]
        plt.imshow(1 - generated_images[i, :, :, 0] * 0.5 + 0.5, cmap='gray')
        plt.axis('off')
        plt.title(str(labels[i].numpy()))

    plt.tight_layout()
    plt.savefig('generated_digits.png')
    print("图片已保存为 generated_digits.png")
    plt.show()

if __name__ == "__main__":
    # 加载生成器模型
    try:
        generator = load_generator('generator.keras')
    except Exception as e:
        print(f"加载模型失败: {e}")
        exit(1)

    # 获取终端输入并验证
    while True:
        user_input = input("请输入数字串（最多8个数字）：").strip()

        # 验证输入
        if not user_input:
            print("错误：输入不能为空，请重新输入！")
            continue
        if len(user_input) > 8:
            print("错误：数字串长度不能超过8个，请重新输入！")
            continue
        if not user_input.isdigit():
            print("错误：输入只能包含数字，请重新输入！")
            continue

        # 转换为数字列表
        digits = [int(c) for c in user_input]
        break

    # 生成图片
    print(f"正在生成数字 {digits} 的图片...")
    generate_digits_from_input(generator, digits)