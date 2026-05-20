package com.example.yolov8localobjectanalyzer.data.datasource

// data/datasource/LocalModelDataSource.kt

import android.content.Context
import android.util.Log
import com.example.yolov8localobjectanalyzer.utils.Constants.TFModelDebugTag
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.Tensor
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.FileInputStream
import java.nio.ByteBuffer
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


        tflite = createInterpreter( model = loadModelFile(modelPath))
        Log.d(TFModelDebugTag, "loadModel: input shape: ${tflite?.getInputTensor(0)?.shape().contentToString()}")
        Log.d(TFModelDebugTag, "loadModel: input data type: ${tflite?.getInputTensor(0)?.dataType()}")
        Log.d(TFModelDebugTag, "loadModel: input Quantization: ${tflite?.getInputTensor(0)?.quantizationParams().toString()}")
        Log.d(TFModelDebugTag, "loadModel: input Quantization Scale: ${tflite?.getInputTensor(0)?.quantizationParams()?.scale}")
        Log.d(TFModelDebugTag, "loadModel: input Quantization zero Point: ${tflite?.getInputTensor(0)?.quantizationParams()?.zeroPoint}")

        Log.d(TFModelDebugTag, "loadModel: output shape: ${tflite?.getOutputTensor(0)?.shape().contentToString()}")
        Log.d(TFModelDebugTag, "loadModel: output data type: ${tflite?.getOutputTensor(0)?.dataType()}")
        Log.d(TFModelDebugTag, "loadModel: output Quantization: ${tflite?.getInputTensor(0)?.quantizationParams().toString()}")
        Log.d(TFModelDebugTag, "loadModel: output scale: ${tflite?.getOutputTensor(0)?.quantizationParams()?.scale}")
        Log.d(TFModelDebugTag, "loadModel: output data type: ${tflite?.getOutputTensor(0)?.quantizationParams()?.zeroPoint}")
        return tflite!!
    }

    fun createInterpreter(model: ByteBuffer): Interpreter {

        val numThreads = Runtime.getRuntime().availableProcessors().coerceAtMost(4)
        // limit to ~4 (usually optimal on phones)

        // 1. Try GPU
        try {
            val compatList = CompatibilityList()
            if (compatList.isDelegateSupportedOnThisDevice) {
                val gpuDelegate = GpuDelegate(compatList.bestOptionsForThisDevice)

                val options = Interpreter.Options().apply {
                    addDelegate(gpuDelegate)
                    setNumThreads(numThreads) // harmless for GPU
                }
                Log.d(TFModelDebugTag, "Using GPU")

                return Interpreter(model, options)
            }
        } catch (e: Exception) {
            Log.e(TFModelDebugTag, "GPU failed: ${e.message}")
        }

        // 2. Try NNAPI
        try {
            val options = Interpreter.Options().apply {
                setUseNNAPI(true)
                setNumThreads(numThreads)
            }
            Log.d(TFModelDebugTag, "Using NNAPI")

            return Interpreter(model, options)
        } catch (e: Exception) {
            Log.e(TFModelDebugTag, "NNAPI failed: ${e.message}")
        }

        // 3. CPU fallback (MOST IMPORTANT for threads)
        val options = Interpreter.Options().apply {
            setNumThreads(numThreads)
        }

        Log.d(TFModelDebugTag, "Using CPU with $numThreads threads")
        return Interpreter(model, options)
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

    fun getDataType(): DataType? {
        return tflite?.getInputTensor(0)?.dataType()
    }
    fun getInputTensor(): Tensor {
        return tflite?.getInputTensor(0)!!
    }

    fun getOutputTensor(): Tensor {
        return tflite?.getOutputTensor(0)!!
    }

    /**
     * Run inference
     */
    fun runInference(inputBuffer: Any, outputBuffer: Any) {
        //tflite?.resizeInput(0, intArrayOf(1, 640, 640, 3)) // change the input tensor
        //tflite?.allocateTensors() //The model has dynamic input shapes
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