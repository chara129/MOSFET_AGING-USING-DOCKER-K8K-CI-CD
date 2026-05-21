import time
import random
import argparse
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

def generate_random_telemetry():
    """
    Generates random MOSFET telemetry data to simulate realistic sensor loads.
    Includes normal and edge cases.
    """
    is_normal = random.random() > 0.3
    
    if is_normal:
        # Healthy/Stable conditions
        return {
            "V_in": round(random.uniform(18.0, 32.0), 2),
            "I_load": round(random.uniform(2.0, 15.0), 2),
            "T_junction": round(random.uniform(40.0, 80.0), 1),
            "V_ripple": round(random.uniform(10.0, 60.0), 1),
            "OperatingHours": round(random.uniform(100, 4000), 0)
        }
    else:
        # Stressed conditions (increases likelihood of classifier failure predict)
        return {
            "V_in": round(random.uniform(10.0, 50.0), 2),
            "I_load": round(random.uniform(15.0, 30.0), 2),
            "T_junction": round(random.uniform(85.0, 148.0), 1),
            "V_ripple": round(random.uniform(90.0, 480.0), 1),
            "OperatingHours": round(random.uniform(5000, 9900), 0)
        }

def send_request(url, timeout=5):
    """
    Sends a single POST request to the prediction endpoint.
    """
    payload = generate_random_telemetry()
    start_time = time.time()
    try:
        response = requests.post(url, json=payload, timeout=timeout)
        duration = time.time() - start_time
        return response.status_code, duration
    except requests.exceptions.RequestException:
        duration = time.time() - start_time
        return 0, duration

def run_load_test(target_url, concurrency, duration):
    """
    Coordinates the multi-threaded load generator.
    """
    print("=" * 60)
    print(f"Starting ML Platform Load Generator")
    print(f"Target Endpoint:  {target_url}")
    print(f"Concurrency:      {concurrency} threads")
    print(f"Test Duration:    {duration} seconds")
    print("=" * 60)
    
    success_count = 0
    failure_count = 0
    total_latency = 0.0
    latencies = []
    
    end_time = time.time() + duration
    requests_sent = 0
    
    # Run requests concurrently
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        while time.time() < end_time:
            # Schedule a batch of tasks equal to concurrency
            futures = [executor.submit(send_request, target_url) for _ in range(concurrency)]
            
            for future in as_completed(futures):
                status_code, req_time = future.result()
                requests_sent += 1
                
                if status_code == 200:
                    success_count += 1
                else:
                    failure_count += 1
                    
                total_latency += req_time
                latencies.append(req_time)
                
            # Quick output reporting every ~100 requests
            if requests_sent % 100 == 0 or requests_sent < 10:
                elapsed = duration - (end_time - time.time())
                rps = requests_sent / elapsed if elapsed > 0 else 0
                print(f"[{elapsed:.1f}s] Sent: {requests_sent} | Success: {success_count} | Errors: {failure_count} | Rate: {rps:.1f} req/s")
                
            # Small delay to throttle execution slightly and avoid local thread starvation
            time.sleep(0.01)
            
    # Final metrics compilation
    actual_duration = duration - (end_time - time.time())
    total_requests = success_count + failure_count
    avg_rps = total_requests / actual_duration if actual_duration > 0 else 0
    avg_latency = (total_latency / total_requests * 1000) if total_requests > 0 else 0
    
    # Sort latencies for percentiles
    latencies.sort()
    p95 = (latencies[int(len(latencies) * 0.95)] * 1000) if len(latencies) > 0 else 0
    
    print("\n" + "=" * 60)
    print("LOAD TEST SUMMARY")
    print("=" * 60)
    print(f"Elapsed Time:         {actual_duration:.2f} seconds")
    print(f"Total Requests:       {total_requests}")
    print(f"Successful Requests:  {success_count} ({(success_count/total_requests)*100:.1f}%)")
    print(f"Error/Failed Requests: {failure_count} ({(failure_count/total_requests)*100:.1f}%)" if total_requests > 0 else "0")
    print(f"Average Throughput:   {avg_rps:.2f} req/s")
    print(f"Average Latency:      {avg_latency:.2f} ms")
    print(f"95th Percentile:      {p95:.2f} ms")
    print("=" * 60)
    
    if avg_rps > 20:
        print("\n[HPA Test Guidance] High throughput achieved! Monitor Kubernetes scaling using:")
        print("    kubectl get hpa ml-api-hpa -w")
        print("    kubectl get pods -l app=ml-api")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-threaded Load Generator for FastAPI ML Platform")
    parser.add_argument(
        "--url", 
        type=str, 
        default="http://localhost:8000/predict", 
        help="Target endpoint URL (default: http://localhost:8000/predict)"
    )
    parser.add_argument(
        "--concurrency", 
        type=int, 
        default=8, 
        help="Number of parallel request threads (default: 8)"
    )
    parser.add_argument(
        "--duration", 
        type=int, 
        default=45, 
        help="Test runtime in seconds (default: 45)"
    )
    
    args = parser.parse_args()
    
    # Handle nodeport vs default localhost address mapping
    target = args.url
    run_load_test(target, args.concurrency, args.duration)
