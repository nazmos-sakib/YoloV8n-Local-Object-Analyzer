package com.example.yolov8localobjectanalyzer.data.datasource

// data/datasource/LocalModelDataSource.kt

import android.content.Context
import android.util.Log
import com.example.yolov8localobjectanalyzer.utils.Constants.TFModelDebugTag
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.FileInputStream
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

class LocalModelDataSource(private val context: Context) {

    private var tflite: Interpreter? = null
    private var gpuDelegate: GpuDelegate? = null

    /**
     * Load TensorFlow Lite model from assets
     * input shape: [1, 640, 640, 3]
     * output shape: [1, 300, 6]
     * data type: FLOAT32
     */
    fun loadModel(modelPath: String): Interpreter {
        // Close existing interpreter if any
        close()

        val modelBuffer = loadModelFile(modelPath)

        // Configure interpreter options
        val options = Interpreter.Options()

        /*public GpuDelegate(
                org.tensorflow.lite.gpu.GpuDelegateFactory.Options options
                )
        public org.tensorflow.lite.gpu.GpuDelegate.Options getBestOptionsForThisDevice()
                */

        // Enable GPU delegate if available
        val compatList = CompatibilityList()
        if (compatList.isDelegateSupportedOnThisDevice) {
            val gpuOptions = compatList.bestOptionsForThisDevice
            Log.d(TFModelDebugTag, "loadModel: GPU Delegate Options: $gpuOptions")
            Log.d(TFModelDebugTag, "loadModel: GPU delegation is supported")
            gpuDelegate = GpuDelegate(gpuOptions)
            //gpuDelegate = GpuDelegate()
            options.addDelegate(gpuDelegate)
        } else {
            // Fall back to NNAPI(Android's Neural Networks API) if GPU not available
            Log.d(TFModelDebugTag, "loadModel: GPU delegation is missing")
            options.setUseNNAPI(true)
        }

        // Don't set threads when GPU is active; it's ignored
        if (!options.delegates.isEmpty()) {
            // GPU/NNAPI active
        } else {
            // Enable multi-threading
            options.setNumThreads(4)
        }

        tflite = Interpreter(modelBuffer, options)
        Log.d(TFModelDebugTag, "loadModel: input shape: ${tflite?.getInputTensor(0)?.shape().contentToString()}")
        Log.d(TFModelDebugTag, "loadModel: output shape: ${tflite?.getOutputTensor(0)?.shape().contentToString()}")
        Log.d(TFModelDebugTag, "loadModel: data type: ${tflite?.getInputTensor(0)?.dataType()}")
        Log.d(TFModelDebugTag, "loadModel: Quantization: ${tflite?.getInputTensor(0)?.quantizationParams()}")
        Log.d(TFModelDebugTag, "loadModel: Quantization Scale: ${tflite?.getInputTensor(0)?.quantizationParams()?.scale}")
        Log.d(TFModelDebugTag, "loadModel: Quantization zero Point: ${tflite?.getInputTensor(0)?.quantizationParams()?.zeroPoint}")
        return tflite!!
    }

    /**
     * Load model file from assets
     */
    private fun loadModelFile(modelPath: String): MappedByteBuffer {
        val assetFileDescriptor = context.assets.openFd(modelPath)
        val assetFileDescriptor2 = context.assets.openFd(modelPath)
        val inputStream = FileInputStream(assetFileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        val startOffset = assetFileDescriptor.startOffset
        val declaredLength = assetFileDescriptor.declaredLength
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
    }

    /**
     * Get input tensor shape
     */
    fun getInputShape(): IntArray? {
        return tflite?.getInputTensor(0)?.shape()
    }

    /**
     * Get output tensor shape
     */
    fun getOutputShape(): IntArray? {
        return tflite?.getOutputTensor(0)?.shape()
    }

    /**
     * Run inference
     */
    fun runInference(inputBuffer: Any, outputBuffer: Any) {
        tflite?.run(inputBuffer, outputBuffer)
    }

    /**
     * Close interpreter and release resources
     */
    fun close() {
        tflite?.close()
        tflite = null
        gpuDelegate?.close()
        gpuDelegate = null
    }
}