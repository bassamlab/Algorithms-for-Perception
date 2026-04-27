function [probs, likelihoods] = helper_calculate_class_probs(classes, mean_value, sig_value)
% Initialize variables
num_classes = size(classes, 1);
likelihoods = zeros(num_classes, length(mean_value));
probs = zeros(num_classes, length(mean_value));

% Plot likelihoods for each class
for i = 1:size(classes, 1)
    % Extract parameters for the class
    class_mu = classes{i, 2};
    class_sig = classes{i, 3};
     
    % Combined standard deviation
    combined_sig = sqrt(class_sig.^2 + sig_value.^2);
    
    % Likelihood
    likelihoods(i,:) = (ones(size(combined_sig)) ./ (sqrt(2 * pi) * combined_sig)) * ...
        exp(-((mean_value - class_mu).^2) / (2 * combined_sig.^2));
end

prior = 0.00001;

% Compute marginal probability
marginal_measured = sum(likelihoods .* prior);

% Compute posterior probabilities
probs = (likelihoods .* prior) ./ marginal_measured;
end