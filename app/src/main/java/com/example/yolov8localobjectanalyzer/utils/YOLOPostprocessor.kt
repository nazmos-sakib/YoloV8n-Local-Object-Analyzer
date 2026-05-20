package com.example.yolov8localobjectanalyzer.utils

// utils/YOLOPostprocessor.kt

import android.graphics.RectF
import android.util.Log
import com.example.yolov8localobjectanalyzer.domain.model.DetectedObject
import com.example.yolov8localobjectanalyzer.domain.model.LetterboxResult
import com.example.yolov8localobjectanalyzer.utils.extentions.mapFromModel
import org.tensorflow.lite.Tensor
import kotlin.math.round

object YOLOPostprocessor {


    /**
     * Parse YOLOv8 output for [1, 300, 6] format
     * Format: [batch, detections, (x1, y1, x2, y2, confidence, class_id)]
     */
    fun parseOutputShapeInt300x6(
        outputArray: Array<Array<ByteArray>>,
        letterBox: LetterboxResult,
        tensor: Tensor
    ): List<DetectedObject> {
        val scale = tensor.quantizationParams().scale
        val zeroPoint = tensor.quantizationParams().zeroPoint

        //Log.d("Int8Debug", "Sample detection raw [0]: ${outputArray[0][0].contentToString()}")

        val dequantizedOutput = dequantizeInt8Output(
            outputArray = outputArray,
            scale = scale,
            zeroPoint = zeroPoint
            )
        val sample = dequantizedOutput[0][0]
        Log.d("Int8Debug", "Sample detection [0]: ${sample.contentToString()}")

        return parseOutputShapeFloat300x6(dequantizedOutput, letterBox)
    }

    fun parseOutputShapeFloat300x6(
        outputArray: Array<Array<FloatArray>>,
        letterBox: LetterboxResult
    ): List<DetectedObject> {
        val detections = outputArray[0] // batch = 1
        val parsed = detections.mapNotNull { parseDetection(it, letterBox) }
        return nonMaximumSuppression(parsed, Constants.NMS_THRESHOLD)
    }

    /**
     * Parse single detection
     */
    private fun parseDetection(
        detection: FloatArray,
        letterBox: LetterboxResult
    ): DetectedObject? {

        val x1 = detection[0]
        val y1 = detection[1]
        val x2 = detection[2]
        val y2 = detection[3]
        val confidence = detection[4]
        val classRaw = detection[5]
        if (confidence < Constants.CONFIDENCE_THRESHOLD ||
            (x1 == 0f && y1 == 0f && x2 == 0f && y2 == 0f)
        ) return null

        val classId = round(classRaw).toInt()

        /*
        * bounding box values between 0 and 1
        * [left=0.0237, top=0.6415, right=0.1758, bottom=0.9997]
        * These are normalized coordinates, NOT pixels.
        * Convert to pixels:
        * pixelX = normalizedX * inputWidth
        * pixelY = normalizedY * inputHeight
        * */
        val boundingBox = RectF(x1, y1, x2, y2).mapFromModel(letterBox)

        val label = Constants.COCO_CLASSES.getOrElse(classId) { "unknown" }

        return DetectedObject(
            boundingBox = boundingBox,
            label = label,
            confidence = confidence,
            classId = classId
        )
    }

    /**
     * NMS
     * Non-Maximum Suppression to remove overlapping detections
     */
    private fun nonMaximumSuppression(
        detections: List<DetectedObject>,
        iouThreshold: Float
    ): List<DetectedObject> {
        if (detections.isEmpty()) return emptyList()

        // Sort by confidence descending
        val sorted = detections.sortedByDescending { it.confidence }
        val selected = mutableListOf<DetectedObject>()

        for (current in sorted) {
            var shouldAdd = true

            for (selectedObj in selected) {
                val iou = calculateIoU(current.boundingBox, selectedObj.boundingBox)
                if (iou > iouThreshold) {
                    shouldAdd = false
                    break
                }
            }

            if (shouldAdd) {
                selected.add(current)
            }
        }

        return selected
    }

    /**
     * Calculate Intersection over Union
     */
    private fun calculateIoU(box1: RectF, box2: RectF): Float {
        val x1 = maxOf(box1.left, box2.left)
        val y1 = maxOf(box1.top, box2.top)
        val x2 = minOf(box1.right, box2.right)
        val y2 = minOf(box1.bottom, box2.bottom)

        val intersection = maxOf(0f, x2 - x1) * maxOf(0f, y2 - y1)
        val area1 = (box1.right - box1.left) * (box1.bottom - box1.top)
        val area2 = (box2.right - box2.left) * (box2.bottom - box2.top)
        val union = area1 + area2 - intersection

        return if (union > 0) intersection / union else 0f
    }



    fun dequantizeInt8Output(
        outputArray: Array<Array<ByteArray>>,
        scale: Float = 0.30588585f,
        zeroPoint: Int = -128
    ): Array<Array<FloatArray>> {
        val result = Array(1) { Array(300) { FloatArray(6) } }

        // Iterate through batch (1), detections (300), and values (6)
        for (b in outputArray.indices) {
            for (i in outputArray[b].indices) {
                for (j in outputArray[b][i].indices) {
                    val int8Val = outputArray[b][i][j].toInt()
                    // Dequantize: (int8_value - zero_point) * scale
                    result[b][i][j] = (int8Val - zeroPoint) * scale
                }
            }
        }

        return result
    }

}