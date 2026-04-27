clc; close all; clear;

% Class parameters: [Mean, StdDev, Prior]
classes = {
    'Pedestrian',   1.0, 0.2;  % Example values
    'Cyclist',      1.8, 0.3;  % Example values
    'Motorcycle',   2.2, 0.5; % Example values
    'Car',          4.8, 0.74; % Example values
    'Truck',        12.0, 2.0; % Example values
};

% Measurement parameters
d_est = [0.124083377091848	0.214423086267403	0.358059826037953	0.416221712308763	0.620642660122686	0.721075573693823	0.812829608002604	0.938496199877654	1.07721954113925	1.31153445923361	1.75690417360693	2.09961024261502	2.58729179678829	2.75512920342278	2.83050811357671	2.80842609359932	2.90667465667665	2.92602282034417	2.94219334957510	2.95288698829529	2.96839809062171	2.96567650055282	2.95511951131541	2.96304231044423	2.95395327287474	2.96546175221608	2.98305941123470	2.98746787133897	3.00962437911637	3.03171672403378	3.10957793355466	3.24921110641693	3.48740992282050	4.00139156756029	4.62153538963025	4.09457675906378	4.12744853990222	3.55484406978089	3.43168220727371	3.27827704809955	3.11615988029300	3.04698253117727	3.02531394055571	3.03641408205949	3.00714399345198	2.98493038578936	2.95777467033925	2.95325808417837	2.94931138047498	2.94433257872078]; % Measured length
sig_est = [0.220578692810779	0.117803919969524	0.122832778141038	0.158355642524330	0.196008940568227	0.215962124320598	0.236919806759436	0.255835289751953	0.274036095892579	0.298220611924582	0.421283962319528	0.445421176801551	0.349086634814992	0.182152013850057	0.129334548816662	0.116506530125157	0.0763287256004649	0.0644105112692418	0.0458432026300040	0.0455477210759381	0.0584099794897196	0.0421885654138444	0.0334827575892708	0.0386692220231433	0.0353108909698110	0.0442715873812225	0.0546798466187686	0.0516761637945831	0.0565699680087091	0.0602949369171815	0.0898142402924047	0.166540904091489	0.303816064583651	0.593686709453596	0.830887606331482	0.620600983419653	0.564046097652576	0.413429722944630	0.267694216027394	0.202561598462621	0.125315471245441	0.0704098071112855	0.0697375926460594	0.0619237772948845	0.0583808627523902	0.0545558294359349	0.0304255658254325	0.0275481255707736	0.0205322960656230	0.0287897368824886];    % Measurement uncertainty
num_datapoints = length(d_est);                   % Number of measurements

% Initialize variables
num_classes = size(classes, 1);

likelihoods = zeros(num_classes, num_datapoints);
probs = zeros(num_classes, num_datapoints);

for i=1:num_datapoints
    [probs(:,i), likelihoods(:,i)] = helper_calculate_class_probs(classes, d_est(i), sig_est(i));
end

% Display results
confidence = max(likelihoods(:,end));
disp('--- Results ---');
fprintf('Confidence: %.2f%%\n', confidence * 100);
disp('---------------');

for i = 1:num_classes
    fprintf('Class: %s\n', classes{i, 1});
    fprintf('Posterior Probability: %.2f%%\n', probs(i)*100);
end

% Calculate upper and lower bounds for the tube
upper_bound = d_est(1:num_datapoints) + sig_est(1:num_datapoints) * 3.0;
lower_bound = d_est(1:num_datapoints) - sig_est(1:num_datapoints) * 3.0;
grid_points = linspace(0,5,num_datapoints);

% Plot estimated vs true length
subplot(2,1,1);
fill([grid_points, fliplr(grid_points)], ...
     [upper_bound, fliplr(lower_bound)], ...
     'r', 'FaceColor', '#EDB120', 'FaceAlpha', 0.2, 'EdgeColor', 'none');
hold on;
plot(grid_points, d_est(1:num_datapoints), 'Color', '#EDB120', 'LineWidth', 2.0);

title('Length Estimation');
xlabel('Time Step');
ylabel('Length');
legend('95% Confidence', 'Length Estimate');
grid on;

% Plot estimated vs true length
subplot(2,1,2);
plot(grid_points, probs, 'LineWidth', 2.0);

title('Class Estimation');
xlabel('Time Step');
ylabel('Probability');
legend('Pedestrian', 'Cyclist', 'Motorcycle', 'Car', 'Truck');
grid on;