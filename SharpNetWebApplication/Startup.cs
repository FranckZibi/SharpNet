using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using log4net;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using SharpNet.Datasets;
using SharpNet.Networks;
using SharpNetWebApplication.Models;

namespace SharpNetWebApplication
{
    public class Startup
    {
        private static readonly ILog Log = LogManager.GetLogger(typeof(Startup));
        
        #region private fields
        private static Network _network;
        private static readonly List<string> ToProcess =  new List<string>();
        #endregion
        #region public fields
        private static readonly IDictionary<string, CancelIdentification> Cache = new ConcurrentDictionary<string, CancelIdentification>();
        #endregion

        private static void ComputationThread(CancellationToken stopping)
        {
            _network = CancelDatabase.GetDefaultNetwork();

            Log.Debug("ComputationThread is starting");
            while (!stopping.IsCancellationRequested)
            {
                var picturePaths = new List<string>();
                lock (ToProcess)
                {
                    picturePaths.AddRange(ToProcess);
                    ToProcess.Clear();
                }
                if (picturePaths.Count != 0)
                {
                    CancelBatch.Process(picturePaths, Cache, first => CancelDatabase.PredictCancelsWithProba(_network,
                        first == 0 ? picturePaths : picturePaths.GetRange(first, picturePaths.Count - first)),
                        stopping.WaitHandle.WaitOne, () => DateTime.Now);
                }
                if (Cache.Count > 1000)
                {
                    //we remove old entries (+30 minuts)
                    foreach (var key in Cache.Keys.ToList())
                    {
                        if (Cache.TryGetValue(key, out var c) && c.IsDone && (DateTime.Now - c.StartComputationDate).TotalMinutes > 30)
                        {
                            Cache.Remove(new KeyValuePair<string, CancelIdentification>(key, c));
                        }
                    }
                }
                Thread.Sleep(1);
            }
        }


        public static CancelIdentification AddComputation(string path)
        {
            Log.Debug("AddComputation of "+path);

            if (string.IsNullOrEmpty(path) || !File.Exists(path))
            {
                Log.Warn(path+" is invalid or missing");
                return new CancelIdentification { Id = path, IsDone = true, Prediction = "Invalid path", PredictionProbability = 0.0, StartComputationDate = DateTime.Now, ComputationTimeInMilliseconds = 0};
            }
            Interlocked.Increment(ref Program.NbRequest);
            lock (ToProcess)
            {
                if (Cache.TryGetValue(path, out var existing) && existing.Error == null)
                {
                    return existing;
                }
                var pending = new CancelIdentification { Id = path, Prediction = "", StartComputationDate = DateTime.Now };
                Cache[path] = pending;
                ToProcess.Add(path);
                return pending;
            }
        }


        public static CancelIdentification GetCancelIdentificationIfAvailable(string path)
        {
            Log.Debug("GetCancelIdentificationIfAvailable of " + path);
            return Cache.TryGetValue(path, out var current) ? current : AddComputation(path);
        }

        public Startup(IConfiguration configuration)
        {
            Configuration = configuration;
        }

        // ReSharper disable once MemberCanBePrivate.Global
        // ReSharper disable once UnusedAutoPropertyAccessor.Global
        public IConfiguration Configuration { get; }

        // This method gets called by the runtime. Use this method to add services to the container.
        public void ConfigureServices(IServiceCollection services)
        {
            services.AddControllers();
        }

        // This method gets called by the runtime. Use this method to configure the HTTP request pipeline.
        // ReSharper disable once UnusedMember.Global
        public void Configure(IApplicationBuilder app, IWebHostEnvironment env, IHostApplicationLifetime lifetime)
        {
            if (env.IsDevelopment())
            {
                app.UseDeveloperExceptionPage();
            }

            app.UseHttpsRedirection();

            app.UseRouting();

            app.UseAuthorization();

            app.UseEndpoints(endpoints =>
            {
                endpoints.MapControllers();
            });

            var stopping = lifetime.ApplicationStopping;
            new Thread(() => ComputationThread(stopping)).Start();
        }
    }
}
