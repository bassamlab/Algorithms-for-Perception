%% Euclidean clustering
function clusters = helper_euclidean_clustering(P, thresh)

visited = false(size(P,1),1);
clusters = {};

for i=1:size(P,1)

    if visited(i)
        continue
    end

    idx = i;
    queue = i;
    visited(i) = true;

    while ~isempty(queue)

        p = queue(1);
        queue(1) = [];

        d = sqrt(sum((P-P(p,:)).^2,2));
        neighbors = find(d<thresh);

        for n = neighbors'

            if ~visited(n)

                visited(n)=true;
                queue(end+1)=n;
                idx(end+1)=n;

            end

        end

    end

    clusters{end+1} = P(idx,:);

end