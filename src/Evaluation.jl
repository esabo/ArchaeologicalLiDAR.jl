module Evaluation

export calculate_metrics, print_metrics

"""
    calculate_metrics(predicted::BitVector, truth::BitVector)
"""
function calculate_metrics(predicted::BitVector, truth::BitVector)
    if length(predicted) != length(truth)
        throw(ArgumentError("Prediction and Truth vectors must be the same length."))
    end
    
    # Standard Confusion Matrix
    TP = sum(predicted .& truth)
    TN = sum((.!predicted) .& (.!truth))
    FP = sum(predicted .& (.!truth))
    FN = sum((.!predicted) .& truth)
    
    total = length(predicted)
    
    # ISPRS Standard Error Metrics
    # Type I: Ground misclassified as non-ground
    type_I_error = (TP + FN) > 0 ? FN / (TP + FN) : 0.0
    
    # Type II: Non-ground misclassified as ground
    type_II_error = (TN + FP) > 0 ? FP / (TN + FP) : 0.0
    
    # Total Error
    total_error = (FP + FN) / total
    
    # Standard Machine Learning Metrics
    precision = (TP + FP) > 0 ? TP / (TP + FP) : 0.0
    recall = (TP + FN) > 0 ? TP / (TP + FN) : 0.0
    f1_score = (precision + recall) > 0 ? 2 * (precision * recall) / (precision + recall) : 0.0
    
    return (
        TypeI = type_I_error,
        TypeII = type_II_error,
        TotalError = total_error,
        Precision = precision,
        Recall = recall,
        F1 = f1_score,
        TP=TP, TN=TN, FP=FP, FN=FN
    )
end

function print_metrics(metrics::NamedTuple)
    println("\n--- ISPRS Ground Filter Evaluation ---")
    println("Type I Error (False Negatives):  ", round(metrics.TypeI * 100, digits=2), "%")
    println("Type II Error (False Positives): ", round(metrics.TypeII * 100, digits=2), "%")
    println("Total Error:                     ", round(metrics.TotalError * 100, digits=2), "%")
    println("--------------------------------------")
    println("Precision: ", round(metrics.Precision, digits=3))
    println("Recall:    ", round(metrics.Recall, digits=3))
    println("F1-Score:  ", round(metrics.F1, digits=3))
    println("--------------------------------------\n")
end

end # module Evaluation