terraform {
  required_version = ">= 1.0.0"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 4.80.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

# 1. Dedicated VPC Network
resource "google_compute_network" "vpc_network" {
  name                    = "ml-platform-vpc"
  auto_create_subnetworks = false
}

# 2. Subnet inside the VPC
resource "google_compute_subnetwork" "subnet" {
  name          = "ml-platform-subnet"
  ip_cidr_range = "10.0.0.0/18"
  region        = var.region
  network       = google_compute_network.vpc_network.name
}

# 3. Google Kubernetes Engine (GKE) Cluster Control Plane
resource "google_container_cluster" "primary" {
  name     = var.cluster_name
  location = var.region

  # We separate cluster control plane creation from node pools
  remove_default_node_pool = true
  initial_node_count       = 1
  network                  = google_compute_network.vpc_network.name
  subnetwork               = google_compute_subnetwork.subnet.name

  # Disabled for learning/testing to allow easy deletion via Terraform
  deletion_protection = false

  ip_allocation_policy {
    cluster_ipv4_cidr_block  = "/14"
    services_ipv4_cidr_block = "/20"
  }
}

# 4. Managed Autoscaling Node Pool
resource "google_container_node_pool" "primary_nodes" {
  name       = "ml-platform-node-pool"
  location   = var.region
  cluster    = google_container_cluster.primary.name
  node_count = var.node_count

  management {
    auto_repair  = true
    auto_upgrade = true
  }

  autoscaling {
    min_node_count = 1
    max_node_count = 5
  }

  node_config {
    preemptible  = true # Saves costs during learning/development
    machine_type = var.node_type

    labels = {
      role = "ml-api-worker"
    }

    # IAM permissions needed for container registry reading
    oauth_scopes = [
      "https://www.googleapis.com/auth/logging.write",
      "https://www.googleapis.com/auth/monitoring",
      "https://www.googleapis.com/auth/devstorage.read_only"
    ]

    metadata = {
      disable-legacy-endpoints = "true"
    }
  }
}
