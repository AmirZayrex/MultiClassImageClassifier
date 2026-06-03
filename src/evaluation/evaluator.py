def evaluate_on_test(model, test_gen):
    """
    Evaluate model on test set and return loss and accuracy.

    Args:
        model: Trained Keras model
        test_gen: Test data generator

    Returns:
        loss: Test loss value
        accuracy: Test accuracy value
    """
    results = model.evaluate(test_gen, verbose=1)

    # model.evaluate returns [loss, accuracy] when metrics=['accuracy']
    if len(results) == 2:
        loss, accuracy = results
    else:
        # If more metrics are present, loss is first, accuracy is second
        loss = results[0]
        accuracy = results[1]

    return loss, accuracy