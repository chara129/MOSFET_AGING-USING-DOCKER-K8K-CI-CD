output "cluster_name" {
  value       = google_container_cluster.primary.name
  description = "The name of the GKE cluster."
}

output "cluster_endpoint" {
  value       = google_container_cluster.primary.endpoint
  description = "The endpoint URL for the Kubernetes Cluster API."
}

output "region" {
  value       = var.region
  description = "The GCP region containing the deployed cluster."
}

output "kubectl_connection_command" {
  value       = "gcloud container clusters get-credentials ${var.cluster_name} --region ${var.region} --project ${var.project_id}"
  description = "Execute this command in your terminal to authenticate kubectl to the cloud cluster."
}
