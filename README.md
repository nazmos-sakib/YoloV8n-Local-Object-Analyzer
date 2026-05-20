# YoloV8n-Local-Object-Analyzer
![Image](app/src/main/res/raw/ss_1.png)
![Image](app/src/main/res/raw/ss_2.png)

# pixel 6a error
```log
FATAL EXCEPTION: main
Process: com.example.yolov8localobjectanalyzer, PID: 17328
java.lang.IllegalArgumentException: Internal error: Failed to apply delegate: Following operations are not supported by GPU delegate:
ADD: Max version supported: 2. Requested version 4.
CAST: Not supported Cast case. Input type: BOOL and output type: INT64
CAST: Not supported Cast case. Input type: FLOAT32 and output type: INT64
CAST: Not supported Cast case. Input type: INT32 and output type: INT64
CAST: Not supported Cast case. Input type: INT64 and output type: FLOAT32
CONCATENATION: OP is supported, but tensor type/shape isn't compatible
    at org.tensorflow.lite.NativeInterpreterWrapper.createInterpreter(Native Method)
    at org.tensorflow.lite.NativeInterpreterWrapper.init(NativeInterpreterWrapper.java:110)
    at org.tensorflow.lite.NativeInterpreterWrapper.<init>(NativeInterpreterWrapper.java:73)
    at org.tensorflow.lite.NativeInterpreterWrapperExperimental.<init>(NativeInterpreterWrapperExperimental.java:36)
    at org.tensorflow.lite.Interpreter.<init>(Interpreter.java:232)
```

# TensorFlowLite datatype error
```log
java.lang.IllegalArgumentException: Cannot copy to a TensorFlowLite tensor (serving_default_images:0) with 1228800 bytes from a Java Buffer with 4915200 bytes.
07:30:05.348 System.err              com...ple.yolov8localobjectanalyzer  W  	at org.tensorflow.lite.TensorImpl.throwIfSrcShapeIsIncompatible(TensorImpl.java:426)
07:30:05.348 System.err              com...ple.yolov8localobjectanalyzer  W  	at org.tensorflow.lite.TensorImpl.setTo(TensorImpl.java:150)
07:30:05.348 System.err              com...ple.yolov8localobjectanalyzer  W  	at org.tensorflow.lite.NativeInterpreterWrapper.run(NativeInterpreterWrapper.java:260)
07:30:05.348 System.err              com...ple.yolov8localobjectanalyzer  W  	at org.tensorflow.lite.InterpreterImpl.runForMultipleInputsOutputs(InterpreterImpl.java:101)
07:30:05.348 System.err              com...ple.yolov8localobjectanalyzer  W  	at org.tensorflow.lite.Interpreter.runForMultipleInputsOutputs(Interpreter.java:95)
07:30:05.348 System.err              com...ple.yolov8localobjectanalyzer  W  	at org.tensorflow.lite.InterpreterImpl.run(InterpreterImpl.java:94)
07:30:05.348 System.err              com...ple.yolov8localobjectanalyzer  W  	at org.tensorflow.lite.Interpreter.run(Interpreter.java:95)
07:30:05.348 System.err              com...ple.yolov8localobjectanalyzer  W  	at com.example.yolov8localobjectanalyzer.data.datasource.LocalModelDataSource.runInference(LocalModelDataSource.kt:118)
07:30:05.348 System.err              com...ple.yolov8localobjectanalyzer  W  	at com.example.yolov8localobjectanalyzer.data.repository.ObjectDetectionRepository.detectObjects(ObjectDetectionRepository.kt:56)
07:30:05.348 System.err              com...ple.yolov8localobjectanalyzer  W  	at com.example.yolov8localobjectanalyzer.ui.viewmodel.CameraViewModel$processFrame$1.invokeSuspend(CameraViewModel.kt:73)
07:30:05.348 System.err              com...ple.yolov8localobjectanalyzer  W  	at kotlin.coroutines.jvm.internal.BaseContinuationImpl.resumeWith(ContinuationImpl.kt:33)
07:30:05.348 System.err              com...ple.yolov8localobjectanalyzer  W  	at kotlinx.coroutines.DispatchedTask.run(DispatchedTask.kt:101)
07:30:05.348 System.err              com...ple.yolov8localobjectanalyzer  W  	at kotlinx.coroutines.internal.LimitedDispatcher$Worker.run(LimitedDispatcher.kt:113)
07:30:05.348 System.err              com...ple.yolov8localobjectanalyzer  W  	at kotlinx.coroutines.scheduling.TaskImpl.run(Tasks.kt:89)
07:30:05.348 System.err              com...ple.yolov8localobjectanalyzer  W  	at kotlinx.coroutines.scheduling.CoroutineScheduler.runSafely(CoroutineScheduler.kt:589)
07:30:05.348 System.err              com...ple.yolov8localobjectanalyzer  W  	at kotlinx.coroutines.scheduling.CoroutineScheduler$Worker.executeTask(CoroutineScheduler.kt:823)
07:30:05.348 System.err              com...ple.yolov8localobjectanalyzer  W  	at kotlinx.coroutines.scheduling.CoroutineScheduler$Worker.runWorker(CoroutineScheduler.kt:720)
07:30:05.348 System.err              com...ple.yolov8localobjectanalyzer  W  	at kotlinx.coroutines.scheduling.CoroutineScheduler$Worker.run(CoroutineScheduler.kt:707)
```

when model is float 32
```text
4 * 640 * 640 * 3 = 4,915,200 bytes
```
But INT8 model expects:
```text
1 * 640 * 640 * 3 = 1,228,800 bytes 
```
# model meta data

### yolo 26 full_integer_quant
model details: `yolo26n_full_integer_quant.tflite`
```bash
19:00:04.391 TF_MODEL_DEBUG_TAG      com...ple.yolov8localobjectanalyzer  D  loadModel: input shape: [1, 640, 640, 3]
19:00:04.391 TF_MODEL_DEBUG_TAG      com...ple.yolov8localobjectanalyzer  D  loadModel: data type: INT8
19:00:04.391 TF_MODEL_DEBUG_TAG      com...ple.yolov8localobjectanalyzer  D  loadModel: Quantization: org.tensorflow.lite.Tensor$QuantizationParams@c6e59c6
19:00:04.391 TF_MODEL_DEBUG_TAG      com...ple.yolov8localobjectanalyzer  D  loadModel: Quantization Scale: 0.003921569
19:00:04.391 TF_MODEL_DEBUG_TAG      com...ple.yolov8localobjectanalyzer  D  loadModel: Quantization zero Point: -128

19:00:04.392 TF_MODEL_DEBUG_TAG      com...ple.yolov8localobjectanalyzer  D  loadModel: output shape: [1, 300, 6]
19:00:04.392 TF_MODEL_DEBUG_TAG      com...ple.yolov8localobjectanalyzer  D  loadModel: output data type: INT8
19:00:04.392 TF_MODEL_DEBUG_TAG      com...ple.yolov8localobjectanalyzer  D  loadModel: output scale: 0.30588585
19:00:04.392 TF_MODEL_DEBUG_TAG      com...ple.yolov8localobjectanalyzer  D  loadModel: output data type: -128
```
sample output after de-quantized
```bash
08:03:14.815 Int8Debug               com...ple.yolov8localobjectanalyzer  D  Sample detection [0]: [0.0, 0.0, 0.30588585, 0.30588585, 0.6117717, 62.09483], conf=0.6117717
```
benchmark:
pixel 6a:
    Delegate: GPU
    Inference FPS : 5-6
    Inference time: 150-200ms

CMF 1:
    Delegate: NNAPI
    Inference FPS : 4-5
    Inference time: 150-200ms
    
