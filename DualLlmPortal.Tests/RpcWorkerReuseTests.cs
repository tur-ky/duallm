using DualLlmPortal;
using static DualLlmPortal.Tests.Fixtures;

namespace DualLlmPortal.Tests;

/// <summary>When a running worker can serve the next launch and when it has to make way.</summary>
public class RpcWorkerReuseTests
{
    private static RpcWorker Worker(PortalConfig config, params string[] ids)
        => LaunchPlan.Build(config, Select(ids)).Workers.Single();

    [Fact]
    public void Changing_the_ticked_cards_replaces_the_shared_worker()
    {
        var config = TwoMachines();
        var both = Worker(config, "gpuA", "gpuB");
        var onlyA = Worker(config, "gpuA");
        var onlyB = Worker(config, "gpuB");

        Assert.False(RemoteWorkers.Conflicts(both, Worker(config, "gpuA", "gpuB")));
        Assert.True(RemoteWorkers.Conflicts(both, onlyA));   // same port
        Assert.True(RemoteWorkers.Conflicts(onlyB, both));   // same card on another port
        Assert.False(RemoteWorkers.Conflicts(onlyA, onlyB));
        Assert.False(RemoteWorkers.Conflicts(both, Worker(config, "workerRam")));
    }

    [Theory]
    [InlineData("/opt/bin/ggml-rpc-server -d CUDA0,CUDA1 -c -H 0.0.0.0 -p 50052", true)]
    [InlineData("/opt/bin/ggml-rpc-server --device CUDA0,CUDA1 --port 50052", true)]
    [InlineData("\"C:\\llama\\ggml-rpc-server.exe\" -d CUDA0,CUDA1 -c -H 0.0.0.0 -p 50052\r", true)]
    [InlineData("/opt/bin/ggml-rpc-server -c -H 0.0.0.0 -p 50052", false)]
    [InlineData("/opt/bin/ggml-rpc-server -d CUDA0 -p 50052", false)]
    [InlineData("/opt/bin/ggml-rpc-server -d CUDA0,CUDA1 -p 500521", false)]
    [InlineData("", false)]
    [InlineData(null, false)]
    public void A_worker_somebody_else_started_must_serve_both_cards(string? listing, bool expected)
        => Assert.Equal(expected, RemoteWorkers.ServesSameDevices(listing, Worker(TwoMachines(), "gpuA", "gpuB")));

    [Fact]
    public void A_worker_for_one_card_is_taken_on_trust_when_it_cannot_be_inspected()
    {
        var single = Worker(TwoMachines(), "gpuA");

        Assert.True(RemoteWorkers.ServesSameDevices(null, single));
        Assert.True(RemoteWorkers.ServesSameDevices("ggml-rpc-server -c -p 50052", single));
        Assert.False(RemoteWorkers.ServesSameDevices("ggml-rpc-server -d CUDA0,CUDA1 -p 50052", single));
    }

    [Fact]
    public void A_windows_host_quotes_the_device_list()
    {
        var config = TwoMachines();
        config.Hosts[0].Os = "windows";
        config.Hosts[0].RpcServerPath = @"C:\llama\ggml-rpc-server.exe";

        var script = RemoteWorkers.BuildWindowsWorkerScript(Worker(config, "gpuA", "gpuB"));

        Assert.Contains("$env:CUDA_VISIBLE_DEVICES = '0,1'", script);
        Assert.Contains("-d 'CUDA0,CUDA1' -c -H 0.0.0.0 -p 50052", script);
    }

    [Fact]
    public void Workers_that_serve_a_model_are_off_limits_until_everything_stops()
    {
        var config = TwoMachines();
        var workers = new RemoteWorkers(config);
        var worker = Worker(config, "gpuA");

        Assert.False(workers.IsServingModel(new[] { worker }));
        workers.MarkServingModel(new[] { worker });
        Assert.True(workers.IsServingModel(new[] { Worker(config, "gpuB") }));   // same host
        workers.StopAll();
        Assert.False(workers.IsServingModel(new[] { worker }));
    }
}
