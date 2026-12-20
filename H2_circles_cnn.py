import keras
import pandas as pd
import tensorflow as tf
from keras.layers import Conv2D, UpSampling2D, Concatenate, Input, Rescaling, SpatialDropout2D, Flatten, Dense

def model_fit(name):
    train, val = keras.utils.image_dataset_from_directory(name, validation_split=0.2, subset="both", seed=42, image_size=(416, 416), batch_size=16, label_mode="int")

    inputs = Input(shape=(416, 416, 3))
    x = Rescaling(1./255)(inputs)

    p1 = Conv2D(64, 3, strides=2, padding="same", activation="relu", kernel_initializer="he_normal")(x)

    p2 = Conv2D(128, 3, strides=2, padding="same", activation="relu", kernel_initializer="he_normal")(p1)

    p3 = Conv2D(256, 3, strides=2, padding="same", activation="relu", kernel_initializer="he_normal")(p2)
    p3 = SpatialDropout2D(0.2)(p3)

    p4 = Conv2D(512, 3, strides=2, padding="same", activation="relu", kernel_initializer="he_normal")(p3)

    p5 = Conv2D(1024, 3, strides=2, padding="same", activation="relu", kernel_initializer="he_normal")(p4)
    p5 = SpatialDropout2D(0.2)(p5)
    x6 = p5
    for _ in range(5):
        x6 = Conv2D(512, 3, padding="same", activation="relu", kernel_initializer="he_normal")(x6)

    num_classes = 2
    num_outputs = 2 + 1 + num_classes
    head_large = Conv2D(num_outputs, 1)(x6)
    head_large = UpSampling2D(interpolation="bilinear")(head_large)
    head_large = UpSampling2D(interpolation="bilinear")(head_large)

    upsamp1 = UpSampling2D(interpolation="bilinear")(x6)
    concat1 = Concatenate()([p4, upsamp1])
    for _ in range(5):
        concat1 = Conv2D(256, 3, padding="same", activation="relu", kernel_initializer="he_normal")(concat1)
    head_medium = Conv2D(num_outputs, 1)(concat1)
    head_medium = UpSampling2D(interpolation="bilinear")(head_medium)
    conv = Conv2D(128, 1, activation="relu", kernel_initializer="he_normal")(concat1)
    upsamp2 = UpSampling2D(interpolation="bilinear")(conv)
    concat2 = Concatenate()([p3, upsamp2])
    for _ in range(5):
        concat2 = Conv2D(256, 3, padding="same", activation="relu", kernel_initializer="he_normal")(concat2)
    head_small = Conv2D(num_outputs, 1)(concat2)
    output = Concatenate(axis=-1)([head_small, head_medium, head_large])
    output = Conv2D(num_classes, 1)(output)
    output = Flatten()(output)
    output = Dense(num_classes, name="classifier")(output)

    return train, val, inputs, output

test = keras.utils.image_dataset_from_directory(r"...", image_size=(416, 416), batch_size=16, label_mode=None, shuffle=False)



train_true = False



if train_true is True:
    with tf.device("/GPU:0"):
        train, val, inputs, output = model_fit("...")

        old_model = keras.models.load_model("...", compile=False)
        model = keras.Model(inputs=inputs, outputs=output)
        old_convs = [l for l in old_model.layers if isinstance(l, Conv2D)]
        new_convs = [l for l in model.layers if isinstance(l, Conv2D)]
        for src, dst in zip(old_convs, new_convs, strict=True):
            dst.set_weights(src.get_weights())
        del old_convs, src
        del old_model

        model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0001), loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"], jit_compile=False)
        model.fit(train, validation_data=val, epochs=10)
        model.save("...")

elif train_true is False:
    model = keras.models.load_model("...", compile=False)

else:
    raise ValueError("train_true must be True or False!")

predictions = model.predict(test)
probabilities = tf.nn.softmax(predictions, axis=-1).numpy()

images = []
for i, pred in enumerate(probabilities):
    class_id = 1 if pred[0] >= 0.8 else 0

    images.append([class_id])

images = pd.DataFrame(images, columns=["Class"])
print((images.index[images["Class"] == 1] + 1).tolist())