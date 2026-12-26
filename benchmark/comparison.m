% Matlab part of the comparison with other libraries, see `comparison.py`.
theta = (0:499) * 360 / 500;

arr = rand(1920, 1920, "single");
tic; R = radon(arr, theta); toc;
tic; iR = iradon(R, theta, "linear", "none"); toc;

x = rand(512, 512, 100, "single");
tic;
for i = 1:size(x, 3)
    y(:, :, i) = radon(x(:, :, i), theta);
end
toc;
tic;
for i = 1:size(y, 3)
    ix(:, :, i) = iradon(y(:, :, i), theta, "linear", "none");
end
toc;
