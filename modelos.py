"""Definição dos 4 classificadores usados no trabalho (Keras / TensorFlow)."""
from tensorflow.keras import layers, models

NUM_CLASSES = 10


def build_mlp(input_shape=(28, 28, 1)):
    """MLP definida pela equipe: 784 -> 512 -> 256 -> 10."""
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Flatten(),
        layers.Dense(512), layers.Activation("relu"),
        layers.Dropout(0.2),
        layers.Dense(256), layers.Activation("relu"),
        layers.Dropout(0.2),
        layers.Dense(NUM_CLASSES), layers.Activation("softmax"),
    ], name="MLP")


def build_lenet(input_shape=(28, 28, 1)):
    """LeNet: CONV(20,5x5) -> POOL -> CONV(50,5x5) -> POOL -> FC(500) -> FC(10)."""
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(20, (5, 5), padding="same"), layers.Activation("relu"),
        layers.MaxPooling2D((2, 2), strides=(2, 2)),
        layers.Conv2D(50, (5, 5), padding="same"), layers.Activation("relu"),
        layers.MaxPooling2D((2, 2), strides=(2, 2)),
        layers.Flatten(),
        layers.Dense(500), layers.Activation("relu"),
        layers.Dense(NUM_CLASSES), layers.Activation("softmax"),
    ], name="LeNet")


def build_minivgg(input_shape=(28, 28, 1)):
    """MiniVGGNet exatamente como a tabela do enunciado (sem BatchNormalization)."""
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), padding="same"), layers.Activation("relu"),
        layers.Conv2D(32, (3, 3), padding="same"), layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        layers.Conv2D(64, (3, 3), padding="same"), layers.Activation("relu"),
        layers.Conv2D(64, (3, 3), padding="same"), layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(512), layers.Activation("relu"),
        layers.Dropout(0.5),
        layers.Dense(NUM_CLASSES), layers.Activation("softmax"),
    ], name="MiniVGG")


def _bloco_residual(x, filtros, stride=1):
    """Bloco residual básico (2 convoluções 3x3) com atalho identidade/projeção."""
    atalho = x
    y = layers.Conv2D(filtros, (3, 3), strides=stride, padding="same")(x)
    y = layers.Activation("relu")(y)
    y = layers.Conv2D(filtros, (3, 3), padding="same")(y)
    if stride != 1 or atalho.shape[-1] != filtros:
        atalho = layers.Conv2D(filtros, (1, 1), strides=stride, padding="same")(atalho)
    y = layers.Add()([y, atalho])
    return layers.Activation("relu")(y)


def build_miniresnet(input_shape=(28, 28, 1)):
    """Mini-ResNet (arquitetura escolhida pela equipe), também sem BatchNormalization."""
    entrada = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, (3, 3), padding="same")(entrada)
    x = layers.Activation("relu")(x)
    x = _bloco_residual(x, 32)
    x = _bloco_residual(x, 32)
    x = _bloco_residual(x, 64, stride=2)   # 28x28 -> 14x14
    x = _bloco_residual(x, 64)
    x = _bloco_residual(x, 128, stride=2)  # 14x14 -> 7x7
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(NUM_CLASSES)(x)
    saida = layers.Activation("softmax")(x)
    return models.Model(entrada, saida, name="MiniResNet")


MODELOS = {
    "MLP": build_mlp,
    "LeNet": build_lenet,
    "MiniVGG": build_minivgg,
    "MiniResNet": build_miniresnet,
}
